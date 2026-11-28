"""模型输出 → 64×64 皮肤。三种输入：

- sheet：图像模型在四视图模板上画的图（I0–I3）
- uv：   图像模型直接画的 1024×1024 展开图（I4）
- json： 文本模型写的像素 JSON（T1–T3）

每种都返回 (皮肤, 质检字典)。质检里的 ok 就是预注册选择规则里的"转换器解析成功"。

单独转换一张：
    python -m tools.xmodel.convert sheet 模型输出.png 皮肤.png
    python -m tools.xmodel.convert uv    模型输出.png 皮肤.png
    python -m tools.xmodel.convert json  模型回复.txt 皮肤.png
"""

from __future__ import annotations

import json
import re
import sys

import numpy as np
from PIL import Image

from . import layout as L

UV_C = 16  # 展开图模板：1 格 = 16 px
_UV_OVER_BLUE = np.array([225, 236, 252])  # 展开图模板里外层区域的底色（layout.uv_template）
BLANK = 238  # 三个通道都高于它 = 没上色（模板的白/浅灰）
OK_UNIFORM, OK_BLANK = 0.90, 0.15  # 质检门槛：格内平涂 ≥90%，未上色 ≤15%

# ---------------------------------------------------------------- 取格子颜色


def _sat(a: np.ndarray) -> np.ndarray:
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1) + a.shape[2:], np.float64)
    s[1:, 1:] = a.cumsum(0).cumsum(1)
    return s


class _Grid:
    """积分图：一次算出一批格子"内部区域"的均值和标准差。内部只取中间 50%，避开格线。"""

    def __init__(self, img: np.ndarray):
        f = img.astype(np.float64)
        self.h, self.w = f.shape[:2]
        self.s1 = _sat(f)
        self.s2 = _sat((f**2).sum(-1))

    def stats(self, x0, y0, cw, ch, inner=0.5):
        m = (1 - inner) / 2
        ax = np.clip(np.round(x0 + cw * m).astype(int), 0, self.w - 1)
        ay = np.clip(np.round(y0 + ch * m).astype(int), 0, self.h - 1)
        bx = np.clip(np.maximum(np.round(x0 + cw * (1 - m)).astype(int), ax + 1), 1, self.w)
        by = np.clip(np.maximum(np.round(y0 + ch * (1 - m)).astype(int), ay + 1), 1, self.h)
        n = (bx - ax) * (by - ay)

        def box(s):
            return s[by, bx] - s[ay, bx] - s[by, ax] + s[ay, ax]

        mean = box(self.s1) / n[:, None]
        var = np.maximum(box(self.s2) / n - (mean**2).sum(-1), 0)
        return mean, np.sqrt(var / 3)


def _score(g, cx, cy, cell, sx, sy, ox, oy, f=1.0, out=None):
    x0, y0 = cx * sx + ox, cy * sy + oy
    if x0.min() < 0 or y0.min() < 0 or (x0 + cell * sx).max() > g.w or (y0 + cell * sy).max() > g.h:
        return 1e18
    mean, sd = g.stats(x0, y0, cell * sx, cell * sy)
    # 第二项：人物格落在白底上要罚（白衣服在各种对齐下都是白的，不影响比较）
    # 第三项：人物外沿一圈（脚下一行、手臂外侧一列）应该是白底；有颜色说明整体错开了一格。
    #         条纹多的角色（钢铁侠）错开一格照样"平"，只有这一项能分辨。
    # 最后一项只用来打破平局：同样平的情况下偏向"没有缩放平移"
    edge = 0.0
    if out is not None:
        ex, ey = out[0] * sx + ox, out[1] * sy + oy
        ok = (ex >= 0) & (ey >= 0) & (ex + cell * sx <= g.w) & (ey + cell * sy <= g.h)
        if ok.any():
            m_out, _ = g.stats(ex[ok], ey[ok], cell * sx, cell * sy)
            edge = 10.0 * (m_out.min(-1) < BLANK).mean()
    return (
        np.minimum(sd, 40).mean()
        + 10.0 * (mean.min(-1) > BLANK).mean()
        + edge
        + 0.05 * (abs(sx - 1) + abs(sy - 1))
        + 0.0002 * (abs(ox) + abs(oy)) * f
    )


def _blank(mean):
    """没上色的格：模板的浅灰（不是纯白——白手套、白衣服是合法的颜色）。"""
    return (mean.min(-1) > BLANK) & (mean.max(-1) < 252)


def _bbox_init(rgb: np.ndarray, s: int = 1):
    """四视图：从"有颜色的像素"的外接框直接估出缩放和平移，作为搜索起点。

    人物所在的行是一整段连续的高密度行（标题、标签、脚注都是零散的细行）；
    在这段行里，最左和最右有颜色的列就是 FRONT 左臂外沿和 LEFT 头部外沿。
    """
    ink = rgb.min(-1) < 225
    rows = ink.sum(1) > 0.02 * rgb.shape[1]
    best, run, start = (0, 0), 0, 0
    for i, r in enumerate(np.r_[rows, False]):
        if r:
            if run == 0:
                start = i
            run += 1
        else:
            if run > best[1] - best[0]:
                best = (start, start + run)
            run = 0
    top, bot = best
    if bot - top < 0.3 * rgb.shape[0]:
        return [(1.0, 1.0, 0.0, 0.0)]
    cols = np.nonzero(ink[top:bot].sum(0) >= 3)[0]
    if len(cols) == 0:
        return [(1.0, 1.0, 0.0, 0.0)]
    left, right = cols[0], cols[-1] + 1
    g = L.geo(s)
    fig_w = (sum(w for _, w in g.VIEWS) + g.GAP * (len(g.VIEWS) - 1)) * g.CELL
    fig_h = g.ROWS * g.CELL
    sx, sy = (right - left) / fig_w, (bot - top) / fig_h
    # 横向外沿可靠；纵向可能被白色的头顶/鞋子骗（白色和背景分不开），所以多给几个起点：
    # 外接框本身、按等比例从顶边算、按等比例从底边算、完全不缩放
    return [
        (sx, sy, left - g.X0 * sx, top - g.Y0 * sy),
        (sx, sx, left - g.X0 * sx, top - g.Y0 * sx),
        (sx, sx, left - g.X0 * sx, bot - (g.Y0 + fig_h) * sx),
        (1.0, 1.0, 0.0, 0.0),
    ]


def _search_from(rgb, cx, cy, cell, start, plan, out=None):
    h, w = rgb.shape[:2]
    best, top = start, 1e18
    for f, ds, do in plan:
        g = _Grid(
            np.array(Image.fromarray(rgb).resize((w // f, h // f), Image.BOX)) if f > 1 else rgb
        )
        sx0, sy0, ox0, oy0 = best
        top = 1e18
        for sx in sx0 + ds:
            for sy in sy0 + ds:
                for ox in ox0 + do:
                    for oy in oy0 + do:
                        o = None if out is None else (out[0] / f, out[1] / f)
                        s = _score(g, cx / f, cy / f, cell / f, sx, sy, ox / f, oy / f, f, o)
                        if s < top:
                            top, best = s, (sx, sy, ox, oy)
    return top, best


def _align(rgb: np.ndarray, cx, cy, cell, init=None, out=None):
    """找 缩放(sx, sy) + 平移(ox, oy)，让"应该是人物的格子"内部最平。

    模型很少逐像素守住模板位置：常见的是整体略缩放、平移若干像素。
    init 可以是一个或多个起点（外接框估计、等比例假设、不缩放）：每个起点各自小范围搜，取最好的；
    没有可用起点时从"不缩放不平移"出发大范围搜。
    """
    inits = init if isinstance(init, list) else ([init] if init is not None else [])
    inits = [i for i in inits if i is not None and 0.7 < i[0] < 1.3 and 0.7 < i[1] < 1.3]
    fine = [
        (2, np.arange(-0.03, 0.0301, 0.006), np.arange(-12, 13, 3)),
        (1, np.arange(-0.004, 0.0041, 0.002), np.arange(-3, 4, 1)),
    ]
    coarse = [
        (4, np.arange(-0.15, 0.151, 0.03), np.arange(-48, 49, 8)),
        (2, np.arange(-0.015, 0.0151, 0.005), np.arange(-8, 9, 2)),
        (1, np.arange(-0.004, 0.0041, 0.002), np.arange(-3, 4, 1)),
    ]
    if inits:
        # 先在 1/4 分辨率给每个起点粗搜一下，只让最好的两个进入细搜（省一半时间）
        pre = [(4, np.arange(-0.03, 0.0301, 0.01), np.arange(-12, 13, 4))]
        screened = sorted(
            (_search_from(rgb, cx, cy, cell, i, pre, out) for i in inits), key=lambda t: t[0]
        )
        top, best = min(
            (_search_from(rgb, cx, cy, cell, sc[1], fine, out) for sc in screened[:2]),
            key=lambda t: t[0],
        )
    else:
        top, best = _search_from(rgb, cx, cy, cell, (1.0, 1.0, 0.0, 0.0), coarse, out)
    g = _Grid(rgb)
    sx, sy, ox, oy = best
    mean, sd = g.stats(cx * sx + ox, cy * sy + oy, cell * sx, cell * sy)
    align = {
        "sx": round(float(sx), 3),
        "sy": round(float(sy), 3),
        "ox": int(round(ox)),
        "oy": int(round(oy)),
        "score": round(float(top), 2),
    }
    return mean, sd, align


def _merge_palette(cols: np.ndarray, tol: int = 14) -> np.ndarray:
    """相差很小的颜色并成一个（模型画"同一种颜色"常有轻微抖动）。按出现次数从多到少归并。"""
    flat = cols.reshape(-1, 3).astype(int)
    vals, inv, counts = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
    centers: list[np.ndarray] = []
    assign = np.empty(len(vals), int)
    for i in np.argsort(-counts):
        for k, c in enumerate(centers):
            if np.abs(c - vals[i]).max() <= tol:
                assign[i] = k
                break
        else:
            assign[i] = len(centers)
            centers.append(vals[i])
    return np.array(centers)[assign][inv.ravel()].reshape(cols.shape).astype(np.uint8)


def _qc(kind, mean, sd, col, align, size):
    uniform = float((sd < 10).mean())
    blank = float(_blank(mean).mean())
    return {
        "kind": kind,
        "ok": uniform >= OK_UNIFORM and blank <= OK_BLANK,
        "uniform_cells": round(uniform, 3),  # 格内是平涂的比例（低 = 没守住网格）
        "blank_cells": round(blank, 3),  # 没上色的人物格比例
        "n_colours": int(len(np.unique(col.reshape(-1, 3), axis=0))),
        "align": align,
        "input_size": list(size),
    }


# ---------------------------------------------------------------- 四视图


def _part_refine(g: _Grid, cx, cy, cell, base, scales, shifts):
    """单个部件（一组格子）在全局对齐的基础上再找自己的缩放+平移。

    缩放以部件左上角为原点（模型常把头画大、但头顶对齐；或者整块偏移几像素）。
    """
    sx0, sy0, ox0, oy0 = base
    x00, y00 = cx.min() * sx0 + ox0, cy.min() * sy0 + oy0  # 部件左上角（全局对齐下）
    rx, ry = cx - cx.min(), cy - cy.min()
    s0 = _score(g, rx, ry, cell, sx0, sy0, x00, y00)
    best = (s0, (sx0, sy0, x00, y00), 1.0)
    for k in scales:
        for dx in shifts:
            for dy in shifts:
                sx, sy = sx0 * k, sy0 * k
                sc = _score(g, rx, ry, cell, sx, sy, x00 + dx, y00 + dy)
                sc += (
                    2.0 * abs(k - 1) + 0.3 * (abs(dx) + abs(dy)) / cell
                )  # 偏向全局解，避免平色块上乱跳
                if sc < best[0]:
                    best = (sc, (sx, sy, x00 + dx, y00 + dy), k)
    # 只有明显更好才离开全局解：模糊、压缩会让"错开一格"和"对齐"几乎一样平
    if best[0] > 0.7 * s0 - 0.5:
        return (s0, (sx0, sy0, x00, y00), 1.0)
    return best


def _outside_cells(s: int):
    """人物外沿一圈应为白底的格子（模板坐标）：每条腿正下方一行，FRONT/BACK 手臂外侧一列。"""
    G = L.geo(s)
    xs, ys = [], []
    for name, _w in G.VIEWS:
        ox = G.view_origin_px(name)
        for px, py, pw, ph in G.PARTS[name]:
            if py + ph == G.ROWS:  # 腿：脚下一行
                for c in range(px, px + pw):
                    xs.append(ox + c * G.CELL)
                    ys.append(G.Y0 + G.ROWS * G.CELL)  # noqa: E702
        if name in ("FRONT", "BACK"):  # 手臂外侧
            w = dict(G.VIEWS)[name]
            for r in range(8 * s, 20 * s):
                xs += [ox - G.CELL, ox + w * G.CELL]
                ys += [G.Y0 + r * G.CELL] * 2
    return np.array(xs, float), np.array(ys, float)


def convert_sheet(img: Image.Image, s: int = 1) -> tuple[Image.Image, dict]:
    """四视图 → 皮肤。先整体对齐，再逐个部件微调（头可放大到 1.35 倍，其余 ±8%）。"""
    G = L.geo(s)
    rgb = np.array(img.convert("RGB").resize((L.W, L.H), Image.LANCZOS))
    cells = G.figure_cells_px()
    cx = np.array([c[3] for c in cells], float)
    cy = np.array([c[4] for c in cells], float)
    # 整体对齐只看身体、手臂、腿：模型最常改动的是头（画大），头交给下面的逐部件微调
    body = np.array([c[1] >= 8 * s for c in cells])
    _, _, align = _align(rgb, cx[body], cy[body], G.CELL, _bbox_init(rgb, s), _outside_cells(s))
    base = (align["sx"], align["sy"], align["ox"], align["oy"])
    mean, sd = _Grid(rgb).stats(
        cx * base[0] + base[2], cy * base[1] + base[3], G.CELL * base[0], G.CELL * base[1]
    )

    # 逐部件微调
    g = _Grid(rgb)
    parts = []
    for name, _w in G.VIEWS:
        for px, py, pw, ph in G.PARTS[name]:
            idx = [
                i
                for i, c in enumerate(cells)
                if c[0] == name and px <= c[2] < px + pw and py <= c[1] < py + ph
            ]
            is_head = py == 0
            scales = np.arange(0.90, 1.351, 0.05) if is_head else np.array([0.96, 1.0, 1.04])
            step = max(1, G.CELL // 3)
            shifts = np.arange(-1.5 * G.CELL, 1.5 * G.CELL + 0.1, step)
            sc, (sx, sy, x0, y0), k = _part_refine(
                g, cx[idx], cy[idx], G.CELL, base, scales, shifts
            )
            rx, ry = cx[idx] - cx[idx].min(), cy[idx] - cy[idx].min()
            m, d = g.stats(rx * sx + x0, ry * sy + y0, G.CELL * sx, G.CELL * sy)
            mean[idx], sd[idx] = m, d
            parts.append(
                {
                    "view": name,
                    "part": [px, py, pw, ph],
                    "scale": round(float(k), 3),
                    "dx": round(float(x0 - (cx[idx].min() * base[0] + base[2])), 1),
                    "dy": round(float(y0 - (cy[idx].min() * base[1] + base[3])), 1),
                }
            )
    col = _merge_palette(np.clip(np.round(mean), 0, 255).astype(np.uint8))
    views = {n: np.zeros((G.ROWS, w, 3), np.uint8) for n, w in G.VIEWS}
    for (name, r, c, _, _), v in zip(cells, col):
        views[name][r, c] = v
    qc = _qc("sheet", mean, sd, col, align, img.size)
    qc["scale"] = s
    moved = [
        p
        for p in parts
        if abs(p["scale"] - 1) > 0.04 or abs(p["dx"]) > G.CELL / 2 or abs(p["dy"]) > G.CELL / 2
    ]
    qc["parts_adjusted"] = moved  # 偏离模板的部件（记录下来，画廊里可以对照）
    skin = G.views_to_skin(views)
    qc["seam"] = seam_score(skin)
    return skin, qc


# ---------------------------------------------------------------- 展开图


def _uv_cells(s: int = 1):
    """标准方块 UV 上所有有效格 (x, y, 是否外层)，按分辨率 s 细分（s=2 → 128×128）。"""
    parts = [
        (0, 0, 8, 8, 8),
        (16, 16, 8, 4, 12),
        (40, 16, 4, 4, 12),
        (32, 48, 4, 4, 12),
        (0, 16, 4, 4, 12),
        (16, 48, 4, 4, 12),
    ]
    over = {
        (0, 0): (32, 0),
        (16, 16): (16, 32),
        (40, 16): (40, 32),
        (32, 48): (48, 48),
        (0, 16): (0, 32),
        (16, 48): (0, 48),
    }
    cells = set()
    for x, y, w, d, h in parts:
        for (bx, by), is_over in (((x, y), False), (over[(x, y)], True)):
            for j in range(d):  # 顶面、底面
                for i in range(2 * w):
                    cells.add((bx + d + i, by + j, is_over))
            for j in range(h):  # 四个侧面
                for i in range(2 * (w + d)):
                    cells.add((bx + i, by + d + j, is_over))
    if s == 1:
        return sorted(cells)
    return sorted(
        {(x * s + i, y * s + j, o) for x, y, o in cells for i in range(s) for j in range(s)}
    )


def _uv_inits(rgb: np.ndarray, s: int):
    """展开图的对齐起点：底层左上角是 (0, 0)、最底一行是第 64·s 行（格子是正方形）；
    外加"不缩放"。"""
    out = [(1.0, 1.0, 0.0, 0.0)]
    ink = rgb.min(-1) < 225
    rows = np.nonzero(ink.sum(1) >= 3)[0]
    cols = np.nonzero(ink.sum(0) >= 3)[0]
    if len(rows) >= 10 and len(cols) >= 10:
        top, bot, left = rows[0], rows[-1] + 1, cols[0]
        k = (bot - top) / (64 * s * UV_C)
        out.insert(0, (k, k, float(left), float(top)))
    return out


def convert_uv(img: Image.Image, s: int = 1) -> tuple[Image.Image, dict]:
    """展开图 → 皮肤。模板画布 = 64·s·16 px（s=1 → 1024，s=2 → 2048），1 格 = 16 px。"""
    n = 64 * s
    rgb = np.array(img.convert("RGB").resize((n * UV_C, n * UV_C), Image.LANCZOS))
    cells = _uv_cells(s)
    base_idx = [k for k, c in enumerate(cells) if not c[2]]
    cx = np.array([c[0] * UV_C for c in cells], float)
    cy = np.array([c[1] * UV_C for c in cells], float)
    # 对齐只用底层格（外层大多该留白）
    mean_b, sd_b, align = _align(rgb, cx[base_idx], cy[base_idx], UV_C, _uv_inits(rgb, s))
    g = _Grid(rgb)
    mean, _ = g.stats(
        cx * align["sx"] + align["ox"],
        cy * align["sy"] + align["oy"],
        UV_C * align["sx"],
        UV_C * align["sy"],
    )
    col = _merge_palette(np.clip(np.round(mean), 0, 255).astype(np.uint8))
    sk = np.zeros((n, n, 4), np.uint8)
    for (x, y, over), v, m in zip(cells, col, mean):
        # 外层留白 = 透明：白、模板浅灰，或模板外层的浅蓝（模型常原样留着它）
        if over and (m.min() > BLANK or np.abs(m - _UV_OVER_BLUE).max() < 20):
            continue
        sk[y, x, :3], sk[y, x, 3] = v, 255
    skin = Image.fromarray(sk, "RGBA")
    qc = _qc("uv", mean_b, sd_b, col[base_idx], align, img.size)
    qc["scale"] = s
    qc["seam"] = seam_score(skin)
    return skin, qc


# ---------------------------------------------------------------- 接缝
_SEAMS = {  # 侧面区域, (相邻正面区域, 正面上的边列), (相邻背面区域, 背面上的边列)；64 单位
    "head_R": ((0, 8, 8, 8), ((8, 8, 8, 8), 0), ((24, 8, 8, 8), 7)),
    "head_L": ((16, 8, 8, 8), ((8, 8, 8, 8), 7), ((24, 8, 8, 8), 0)),
    "arm_R": ((40, 20, 4, 12), ((44, 20, 4, 12), 0), ((52, 20, 4, 12), 3)),
    "arm_L": ((40, 52, 4, 12), ((36, 52, 4, 12), 3), ((44, 52, 4, 12), 0)),
    "leg_R": ((0, 20, 4, 12), ((4, 20, 4, 12), 0), ((12, 20, 4, 12), 3)),
    "leg_L": ((24, 52, 4, 12), ((20, 52, 4, 12), 3), ((28, 52, 4, 12), 0)),
}


def seam_score(skin: Image.Image) -> dict:
    """正面/背面与侧面交界处，两侧颜色的平均差（各通道最大差，0–255，越小越连贯）。

    参考：社区优质皮肤头部约 23、四肢约 11–16；Seedream 四视图版头部约 98。
    """
    a = np.array(skin.convert("RGBA")).astype(int)
    s = a.shape[1] // 64
    out = {}
    for name, (side, (fr, fc), (bk, bc)) in _SEAMS.items():

        def column(reg, c):
            x, y, w, h = [v * s for v in reg]
            return a[y : y + h, x + c * s + (0 if c == 0 else s - 1), :3]

        sw = side[2]
        f_idx, b_idx = (sw - 1, 0) if name.endswith("R") else (0, sw - 1)
        d = (
            np.abs(column(fr, fc) - column(side, f_idx)).max(-1).mean()
            + np.abs(column(bk, bc) - column(side, b_idx)).max(-1).mean()
        ) / 2
        out[name] = round(float(d), 1)
    out["head"] = round((out["head_R"] + out["head_L"]) / 2, 1)
    out["all"] = round(float(np.mean([out[k] for k in _SEAMS])), 1)
    return out


# ---------------------------------------------------------------- 像素 JSON


def _extract_json(text: str):
    """从回复里取出最后一个能解析的 {...}（T2 会先写规划再给 JSON）。"""
    text = re.sub(r"```(?:json)?", "", text)
    starts = [m.start() for m in re.finditer(r"\{", text)]
    for st in starts:
        depth = 0
        for i in range(st, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(re.sub(r"//[^\n]*", "", text[st : i + 1]))
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict) and "front" in obj:
                        return obj
                    break
    return None


def _hex(h: str):
    h = h.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def convert_json(text: str, k: int = 1) -> tuple[Image.Image | None, dict]:
    """k=1：64×64；k=2：128×128（每个视角行数、宽度都翻倍）。"""
    G = L.geo(k)
    obj = _extract_json(text)
    if obj is None:
        return None, {"kind": "json", "ok": False, "error": "no JSON with a 'front' key found"}
    problems: list[str] = []
    try:
        pal = {k: _hex(v) for k, v in obj.get("palette", {}).items()}
    except Exception as e:  # noqa: BLE001
        return None, {"kind": "json", "ok": False, "error": f"bad palette: {e}"}
    views, bad_cells, total = {}, 0, 0
    for name, w in G.VIEWS:
        rows = obj.get(name.lower())
        if not isinstance(rows, list):
            return None, {"kind": "json", "ok": False, "error": f"missing view {name}"}
        if len(rows) != G.ROWS:
            problems.append(f"{name}: {len(rows)} rows")
        rows = (list(rows) + [""] * G.ROWS)[: G.ROWS]
        mask = G.figure_mask(name)
        v = np.zeros((G.ROWS, w, 3), np.uint8)
        filled = []
        for r in range(G.ROWS):
            row = str(rows[r])
            if len(row) != w:
                problems.append(f"{name} row {r}: width {len(row)}")
            row = (row + "." * w)[:w]
            for c in range(w):
                if not mask[r, c]:
                    continue
                total += 1
                ch = row[c]
                if ch in pal:
                    v[r, c] = pal[ch]
                    filled.append(pal[ch])
                else:
                    bad_cells += 1
                    v[r, c] = (255, 0, 255)  # 洋红 = 缺色，一眼可见
        views[name] = v
    skin = G.views_to_skin(views)
    qc = {
        "kind": "json",
        "n_colours": len(pal),
        "bad_cells": round(bad_cells / max(total, 1), 3),  # 人物格里写了 "." 或调色板外字符
        "shape_problems": len(problems),
        "problems": problems[:10],
    }
    qc["ok"] = qc["bad_cells"] <= OK_BLANK and len(problems) <= 4
    return skin, qc


def convert(kind: str, data, k: int = 1, model: str = "classic") -> tuple[Image.Image | None, dict]:
    if kind == "json":
        return convert_json(data, k)
    if kind == "sheet":
        return convert_sheet(data, k)
    if kind == "uv":
        return convert_uv(data, k)
    if kind == "render":
        from .convert3d import convert_render_kind

        return convert_render_kind(data, k, model)
    raise ValueError(kind)


if __name__ == "__main__":
    kind, src, dst = sys.argv[1:4]
    data = open(src, encoding="utf-8").read() if kind == "json" else Image.open(src)
    skin, qc = convert(kind, data)
    print(json.dumps(qc, ensure_ascii=False, indent=1))
    if skin is not None:
        skin.save(dst)
