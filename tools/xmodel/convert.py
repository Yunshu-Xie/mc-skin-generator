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

UV_C = 16                 # 展开图模板：1 格 = 16 px
BLANK = 238               # 三个通道都高于它 = 没上色（模板的白/浅灰）
OK_UNIFORM, OK_BLANK = 0.90, 0.15   # 质检门槛：格内平涂 ≥90%，未上色 ≤15%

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
        self.s2 = _sat((f ** 2).sum(-1))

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
        var = np.maximum(box(self.s2) / n - (mean ** 2).sum(-1), 0)
        return mean, np.sqrt(var / 3)


def _score(g, cx, cy, cell, sx, sy, ox, oy, f=1.0):
    x0, y0 = cx * sx + ox, cy * sy + oy
    if x0.min() < 0 or y0.min() < 0 or (x0 + cell * sx).max() > g.w or (y0 + cell * sy).max() > g.h:
        return 1e18
    mean, sd = g.stats(x0, y0, cell * sx, cell * sy)
    # 第二项：人物格落在白底上要罚（白衣服在各种对齐下都是白的，不影响比较）
    # 最后一项只用来打破平局：同样平的情况下偏向"没有缩放平移"
    return (np.minimum(sd, 40).mean() + 10.0 * (mean.min(-1) > BLANK).mean()
            + 0.05 * (abs(sx - 1) + abs(sy - 1)) + 0.0002 * (abs(ox) + abs(oy)) * f)


def _blank(mean):
    """没上色的格：模板的浅灰（不是纯白——白手套、白衣服是合法的颜色）。"""
    return (mean.min(-1) > BLANK) & (mean.max(-1) < 252)


def _bbox_init(rgb: np.ndarray):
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
        return None
    cols = np.nonzero(ink[top:bot].sum(0) >= 3)[0]
    if len(cols) == 0:
        return None
    left, right = cols[0], cols[-1] + 1
    fig_w = (sum(w for _, w in L.VIEWS) + L.GAP * (len(L.VIEWS) - 1)) * L.CELL
    fig_h = L.ROWS * L.CELL
    sx, sy = (right - left) / fig_w, (bot - top) / fig_h
    return sx, sy, left - L.X0 * sx, top - L.Y0 * sy


def _uv_init(rgb: np.ndarray):
    """展开图：底层的左上角是 (0, 0)，最底一行是第 64 行。由此估出起点（格子是正方形，sx = sy）。"""
    ink = rgb.min(-1) < 225
    rows = np.nonzero(ink.sum(1) >= 3)[0]
    cols = np.nonzero(ink.sum(0) >= 3)[0]
    if len(rows) < 10 or len(cols) < 10:
        return None
    top, bot, left = rows[0], rows[-1] + 1, cols[0]
    s = (bot - top) / (64 * UV_C)
    return s, s, float(left), float(top)


def _align(rgb: np.ndarray, cx, cy, cell, init=None):
    """找 缩放(sx, sy) + 平移(ox, oy)，让"应该是人物的格子"内部最平。

    模型很少逐像素守住模板位置：常见的是整体略缩放、平移若干像素。
    有外接框估计时从它出发小范围搜；没有就从"不缩放不平移"出发大范围搜。
    """
    h, w = rgb.shape[:2]
    if init is not None and 0.7 < init[0] < 1.3 and 0.7 < init[1] < 1.3:
        best = init
        plan = [(2, np.arange(-0.03, 0.0301, 0.006), np.arange(-12, 13, 3)),
                (1, np.arange(-0.004, 0.0041, 0.002), np.arange(-3, 4, 1))]
    else:
        best = (1.0, 1.0, 0.0, 0.0)
        plan = [(4, np.arange(-0.15, 0.151, 0.03), np.arange(-48, 49, 8)),
                (2, np.arange(-0.015, 0.0151, 0.005), np.arange(-8, 9, 2)),
                (1, np.arange(-0.004, 0.0041, 0.002), np.arange(-3, 4, 1))]
    top = 1e18
    for f, ds, do in plan:
        g = _Grid(np.array(Image.fromarray(rgb).resize((w // f, h // f), Image.BOX)) if f > 1 else rgb)
        sx0, sy0, ox0, oy0 = best
        top = 1e18
        for sx in sx0 + ds:
            for sy in sy0 + ds:
                for ox in ox0 + do:
                    for oy in oy0 + do:
                        s = _score(g, cx / f, cy / f, cell / f, sx, sy, ox / f, oy / f, f)
                        if s < top:
                            top, best = s, (sx, sy, ox, oy)
    g = _Grid(rgb)
    sx, sy, ox, oy = best
    mean, sd = g.stats(cx * sx + ox, cy * sy + oy, cell * sx, cell * sy)
    align = {"sx": round(float(sx), 3), "sy": round(float(sy), 3), "ox": int(round(ox)),
             "oy": int(round(oy)), "score": round(float(top), 2)}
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
        "kind": kind, "ok": uniform >= OK_UNIFORM and blank <= OK_BLANK,
        "uniform_cells": round(uniform, 3),   # 格内是平涂的比例（低 = 没守住网格）
        "blank_cells": round(blank, 3),       # 没上色的人物格比例
        "n_colours": int(len(np.unique(col.reshape(-1, 3), axis=0))),
        "align": align, "input_size": list(size),
    }

# ---------------------------------------------------------------- 四视图


def convert_sheet(img: Image.Image) -> tuple[Image.Image, dict]:
    rgb = np.array(img.convert("RGB").resize((L.W, L.H), Image.LANCZOS))
    cells = L.figure_cells_px()
    cx = np.array([c[3] for c in cells], float)
    cy = np.array([c[4] for c in cells], float)
    mean, sd, align = _align(rgb, cx, cy, L.CELL, _bbox_init(rgb))
    col = _merge_palette(np.clip(np.round(mean), 0, 255).astype(np.uint8))
    views = {n: np.zeros((L.ROWS, w, 3), np.uint8) for n, w in L.VIEWS}
    for (name, r, c, _, _), v in zip(cells, col):
        views[name][r, c] = v
    return L.views_to_skin(views), _qc("sheet", mean, sd, col, align, img.size)

# ---------------------------------------------------------------- 展开图


def _uv_cells():
    """标准方块 UV：每个部件 (x, y, 宽 w, 深 d, 高 h)；顶面/底面一行，四个侧面一行。"""
    parts = [(0, 0, 8, 8, 8), (16, 16, 8, 4, 12), (40, 16, 4, 4, 12), (32, 48, 4, 4, 12),
             (0, 16, 4, 4, 12), (16, 48, 4, 4, 12)]
    over = {(0, 0): (32, 0), (16, 16): (16, 32), (40, 16): (40, 32), (32, 48): (48, 48),
            (0, 16): (0, 32), (16, 48): (0, 48)}
    cells = set()
    for x, y, w, d, h in parts:
        for (bx, by), is_over in (((x, y), False), (over[(x, y)], True)):
            for j in range(d):                       # 顶面、底面
                for i in range(2 * w):
                    cells.add((bx + d + i, by + j, is_over))
            for j in range(h):                       # 四个侧面
                for i in range(2 * (w + d)):
                    cells.add((bx + i, by + d + j, is_over))
    return sorted(cells)


def convert_uv(img: Image.Image) -> tuple[Image.Image, dict]:
    rgb = np.array(img.convert("RGB").resize((64 * UV_C, 64 * UV_C), Image.LANCZOS))
    cells = _uv_cells()
    base_idx = [k for k, c in enumerate(cells) if not c[2]]
    cx = np.array([c[0] * UV_C for c in cells], float)
    cy = np.array([c[1] * UV_C for c in cells], float)
    # 对齐只用底层格（外层大多该留白）
    mean_b, sd_b, align = _align(rgb, cx[base_idx], cy[base_idx], UV_C, _uv_init(rgb))
    g = _Grid(rgb)
    mean, _ = g.stats(cx * align["sx"] + align["ox"], cy * align["sy"] + align["oy"],
                      UV_C * align["sx"], UV_C * align["sy"])
    col = _merge_palette(np.clip(np.round(mean), 0, 255).astype(np.uint8))
    s = np.zeros((64, 64, 4), np.uint8)
    for (x, y, over), v, m in zip(cells, col, mean):
        if over and m.min() > BLANK:      # 外层留白（白或浅灰）= 透明
            continue
        s[y, x, :3], s[y, x, 3] = v, 255
    col_b = col[base_idx]
    return Image.fromarray(s, "RGBA"), _qc("uv", mean_b, sd_b, col_b, align, img.size)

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
                        obj = json.loads(re.sub(r"//[^\n]*", "", text[st:i + 1]))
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
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def convert_json(text: str) -> tuple[Image.Image | None, dict]:
    obj = _extract_json(text)
    if obj is None:
        return None, {"kind": "json", "ok": False, "error": "no JSON with a 'front' key found"}
    problems: list[str] = []
    try:
        pal = {k: _hex(v) for k, v in obj.get("palette", {}).items()}
    except Exception as e:  # noqa: BLE001
        return None, {"kind": "json", "ok": False, "error": f"bad palette: {e}"}
    views, bad_cells, total = {}, 0, 0
    for name, w in L.VIEWS:
        rows = obj.get(name.lower())
        if not isinstance(rows, list):
            return None, {"kind": "json", "ok": False, "error": f"missing view {name}"}
        if len(rows) != L.ROWS:
            problems.append(f"{name}: {len(rows)} rows")
        rows = (list(rows) + [""] * L.ROWS)[:L.ROWS]
        mask = L.figure_mask(name)
        v = np.zeros((L.ROWS, w, 3), np.uint8)
        filled = []
        for r in range(L.ROWS):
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
                    v[r, c] = (255, 0, 255)       # 洋红 = 缺色，一眼可见
        views[name] = v
    skin = L.views_to_skin(views)
    qc = {
        "kind": "json",
        "n_colours": len(pal),
        "bad_cells": round(bad_cells / max(total, 1), 3),   # 人物格里写了 "." 或调色板外字符
        "shape_problems": len(problems),
        "problems": problems[:10],
    }
    qc["ok"] = qc["bad_cells"] <= OK_BLANK and len(problems) <= 4
    return skin, qc


def convert(kind: str, data) -> tuple[Image.Image | None, dict]:
    if kind == "sheet":
        return convert_sheet(data)
    if kind == "uv":
        return convert_uv(data)
    if kind == "json":
        return convert_json(data)
    raise ValueError(kind)


if __name__ == "__main__":
    kind, src, dst = sys.argv[1:4]
    data = open(src, encoding="utf-8").read() if kind == "json" else Image.open(src)
    skin, qc = convert(kind, data)
    print(json.dumps(qc, ensure_ascii=False, indent=1))
    if skin is not None:
        skin.save(dst)
