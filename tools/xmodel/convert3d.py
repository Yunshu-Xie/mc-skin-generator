"""固定机位渲染图 → 皮肤（与 render3d.Rig 配套）。

步骤
1. 把生成图缩放到模板尺寸（宽 2×W，高 H），左右两格分开处理。
2. 对齐：生成图的人物剪影（非白像素）对模板剪影找最佳缩放 + 平移（先粗后细，IoU 最大）。
3. 取色：模板里每个人物像素都知道自己属于哪个皮肤格子；只用格子中心那一块
   （格内位置 0.2–0.8）的像素，按对齐变换去生成图里取色，每个格子取中位数，
   再除以该面的明暗系数（模板/示例的渲染带了固定明暗）。
4. 看不见的面（四肢内侧、身体侧面、底面）用相邻可见面的边缘颜色补。
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .render3d import FACES, SHADE, Rig, boxes_for

WHITE_T = 247  # 三通道都 ≥ 这个值算背景


def _fg(a: np.ndarray) -> np.ndarray:
    return ~(a[..., :3] >= WHITE_T).all(-1)


def _warp_mask(m: np.ndarray, sx, sy, dx, dy, shape, f: int = 1) -> np.ndarray:
    """模板坐标 p → 生成图坐标 q = c + s·(p − c) + d；返回模板网格（每 f 像素取一点）上
    "对应位置是不是前景"。"""
    H, W = shape
    cy, cx = H / 2, W / 2
    ii, jj = np.mgrid[0:H:f, 0:W:f]
    qi = np.round(cy + sy * (ii - cy) + dy).astype(int)
    qj = np.round(cx + sx * (jj - cx) + dx).astype(int)
    ok = (qi >= 0) & (qi < m.shape[0]) & (qj >= 0) & (qj < m.shape[1])
    out = np.zeros(ii.shape, bool)
    out[ok] = m[qi[ok], qj[ok]]
    return out


def _align(tmask: np.ndarray, gmask: np.ndarray):
    """找 (sx, sy, dx, dy) 让 warp 后的生成剪影与模板剪影 IoU 最大。粗搜在 1/4 分辨率。"""

    def iou(a, b):
        u = (a | b).sum()
        return (a & b).sum() / u if u else 0.0

    f = 4
    tm = tmask[::f, ::f]
    # 用包围盒给初值
    ty, tx = np.nonzero(tmask)
    gy, gx = np.nonzero(gmask)
    if len(gy) == 0:
        return (1.0, 1.0, 0.0, 0.0), 0.0
    sy0 = (gy.max() - gy.min()) / max(1, ty.max() - ty.min())
    sx0 = (gx.max() - gx.min()) / max(1, tx.max() - tx.min())
    H, W = tmask.shape
    best = (-1, None)
    cands = []
    for sy in sy0 * np.array([0.92, 0.96, 1.0, 1.04, 1.08]):
        for sx in sx0 * np.array([0.92, 0.96, 1.0, 1.04, 1.08]):
            # 平移初值：让包围盒对齐
            dy = gy.min() - (H / 2 + sy * (ty.min() - H / 2))
            dx = (gx.min() + gx.max()) / 2 - (W / 2 + sx * ((tx.min() + tx.max()) / 2 - W / 2))
            cands.append((sx, sy, dx, dy))
    for sx, sy, dx, dy in cands:
        for ddx in (-24, -12, 0, 12, 24):
            for ddy in (-24, -12, 0, 12, 24):
                v = iou(tm, _warp_mask(gmask, sx, sy, dx + ddx, dy + ddy, tmask.shape, f))
                if v > best[0]:
                    best = (v, (sx, sy, dx + ddx, dy + ddy))
    # 细搜（1/2 分辨率）
    sx, sy, dx, dy = best[1]
    tm2 = tmask[::2, ::2]
    best = (iou(tm2, _warp_mask(gmask, sx, sy, dx, dy, tmask.shape, 2)), best[1])
    for step_s, step_d in ((0.02, 6), (0.01, 3), (0.005, 1)):
        improved = True
        while improved:
            improved = False
            for nsx, nsy, ndx, ndy in (
                (sx + step_s, sy, dx, dy),
                (sx - step_s, sy, dx, dy),
                (sx, sy + step_s, dx, dy),
                (sx, sy - step_s, dx, dy),
                (sx, sy, dx + step_d, dy),
                (sx, sy, dx - step_d, dy),
                (sx, sy, dx, dy + step_d),
                (sx, sy, dx, dy - step_d),
            ):
                v = iou(tm2, _warp_mask(gmask, nsx, nsy, ndx, ndy, tmask.shape, 2))
                if v > best[0] + 1e-5:
                    best = (v, (nsx, nsy, ndx, ndy))
                    sx, sy, dx, dy = best[1]
                    improved = True
    return best[1], best[0]


def _face_regions(s: int, model: str = "classic"):
    """每个盒子每个面在皮肤上的矩形 (x, y, w, h)，s 倍分辨率。"""
    out = {}
    for n, x0, x1, y0, y1, z0, z1, U, V in boxes_for(model):
        w, h, d = x1 - x0, y1 - y0, z1 - z0
        r = {
            "top": (U + d, V, w, d),
            "bottom": (U + d + w, V, w, d),
            "right": (U, V + d, d, h),
            "front": (U + d, V + d, w, h),
            "left": (U + d + w, V + d, d, h),
            "back": (U + 2 * d + w, V + d, w, h),
        }
        out[n] = {k: tuple(v * s for v in vv) for k, vv in r.items()}
    return out


def fill_hidden(skin: np.ndarray, known: np.ndarray, s: int, model: str = "classic") -> np.ndarray:
    """看不见的格子。部分被挡住的面：从同一面最近的已知格子补。整面看不见的：
    侧面按"前半取正面边缘列、后半取背面边缘列"，底面取正面最底行，顶面取正面最顶行。"""
    a = skin.copy()
    known = known.copy()
    reg = _face_regions(s, model)
    # 先补"部分被挡住"的面：只要这个面上有看得见的格子，缺的格子就从同一面最近的
    # 已知格子取色（逐圈向外扩）。典型的是身体正面最上面一排——头比身体厚，
    # 在固定机位下会挡住它；不补的话这一排是黑的，游戏里看就是脖子上一道黑线。
    for faces in reg.values():
        for x, y, w, h in faces.values():
            k = known[y : y + h, x : x + w]
            if k.all() or not k.any():
                continue
            blk = a[y : y + h, x : x + w]
            while not k.all():
                grow = np.zeros_like(k)
                src = np.zeros(k.shape + (2,), int)
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nb = np.zeros_like(k)
                    ys = slice(max(0, dy), h + min(0, dy))
                    yd = slice(max(0, -dy), h + min(0, -dy))
                    xs = slice(max(0, dx), w + min(0, dx))
                    xd = slice(max(0, -dx), w + min(0, -dx))
                    nb[yd, xd] = k[ys, xs]
                    new = nb & ~k & ~grow
                    src[new] = (dy, dx)
                    grow |= new
                for yy, xx in zip(*np.nonzero(grow)):
                    dy, dx = src[yy, xx]
                    blk[yy, xx] = blk[yy + dy, xx + dx]
                k |= grow
    for n, faces in reg.items():
        fx, fy, fw, fh = faces["front"]
        bx, by, bw, bh = faces["back"]
        for side in ("right", "left"):
            x, y, w, h = faces[side]
            blk = known[y : y + h, x : x + w]
            if blk.all():
                continue
            F = a[fy : fy + fh, fx] if side == "right" else a[fy : fy + fh, fx + fw - 1]
            B = a[by : by + bh, bx + bw - 1] if side == "right" else a[by : by + bh, bx]
            for i in range(w):
                t = (w - 1 - i) / max(1, w - 1) if side == "right" else i / max(1, w - 1)
                col = F if t < 0.5 else B
                sel = ~known[y : y + h, x + i]
                a[y : y + h, x + i][sel] = col[sel]
        x, y, w, h = faces["bottom"]
        if not known[y : y + h, x : x + w].all():
            row = a[fy + fh - 1, fx : fx + fw]
            for j in range(h):
                sel = ~known[y + j, x : x + w]
                a[y + j, x : x + w][sel] = row[sel]
        x, y, w, h = faces["top"]
        if not known[y : y + h, x : x + w].all():
            row = a[fy, fx : fx + fw]
            for j in range(h):
                sel = ~known[y + j, x : x + w]
                a[y + j, x : x + w][sel] = row[sel]
    return a


def convert_render(img: Image.Image, rig: Rig, shade: bool = True):
    """生成的双格渲染图 → (皮肤 RGBA, qc 字典)。"""
    s = rig.s
    W, H = rig.cam.W, rig.cam.H
    g = np.array(img.convert("RGB").resize((2 * W, H), Image.LANCZOS)).astype(float)
    N = 64 * s
    vals = {}
    qc = {"panels": []}
    for k, (bid, fid, iu, iv, fu, fv) in enumerate(rig.panels):
        gp = g[:, k * W : (k + 1) * W]
        tmask = bid >= 0
        (sx, sy, dx, dy), iou = _align(tmask, _fg(gp))
        qc["panels"].append(
            {
                "sx": round(sx, 3),
                "sy": round(sy, 3),
                "dx": round(dx, 1),
                "dy": round(dy, 1),
                "iou": round(float(iou), 3),
            }
        )
        core = tmask & (fu > 0.2) & (fu < 0.8) & (fv > 0.2) & (fv < 0.8)
        ii, jj = np.nonzero(core)
        qi = np.round(H / 2 + sy * (ii - H / 2) + dy).astype(int)
        qj = np.round(W / 2 + sx * (jj - W / 2) + dx).astype(int)
        ok = (qi >= 0) & (qi < H) & (qj >= 0) & (qj < W)
        ii, jj, qi, qj = ii[ok], jj[ok], qi[ok], qj[ok]
        col = gp[qi, qj]
        if shade:
            gain = np.array([SHADE[FACES[f]] for f in range(6)])[fid[ii, jj]]
            col = col / gain[:, None]
        key = iv[ii, jj] * N + iu[ii, jj]
        vals.setdefault("k", []).append(key)
        vals.setdefault("c", []).append(col)
    skin = np.zeros((N, N, 4), np.uint8)
    known = np.zeros((N, N), bool)
    K = np.concatenate(vals["k"])
    C = np.concatenate(vals["c"])
    order = np.argsort(K, kind="stable")
    K, C = K[order], C[order]
    uk, start = np.unique(K, return_index=True)
    for kk, a0, a1 in zip(uk, start, list(start[1:]) + [len(K)]):
        v, u = divmod(int(kk), N)
        skin[v, u, :3] = np.clip(np.median(C[a0:a1], 0), 0, 255)
        skin[v, u, 3] = 255
        known[v, u] = True
    # 所有身体格子（含看不见的）都要不透明
    body = np.zeros((N, N), bool)
    for faces in _face_regions(s, rig.model).values():
        for x, y, w, h in faces.values():
            body[y : y + h, x : x + w] = True
    qc["visible_frac"] = round(float(known[body].mean()), 3)
    skin = fill_hidden(skin, known, s, rig.model)
    skin[body, 3] = 255
    qc["iou_min"] = min(p["iou"] for p in qc["panels"])
    return Image.fromarray(skin), qc, known


_RIGS: dict[tuple[int, str], Rig] = {}
IOU_OK = 0.85  # 两格剪影与模板的重合度都 ≥ 这个值，才算"按模板画了"


def get_rig(s: int, model: str = "classic") -> Rig:
    if (s, model) not in _RIGS:
        _RIGS[(s, model)] = Rig(s=s, model=model)
    return _RIGS[(s, model)]


def convert_render_kind(img: Image.Image, s: int = 1, model: str = "classic"):
    """run.py 用：返回 (皮肤, qc)；qc["ok"] = 两格剪影都对得上模板。"""
    skin, qc, _known = convert_render(img, get_rig(s, model))
    qc.update({"kind": "render", "scale": s, "model": model, "ok": qc["iou_min"] >= IOU_OK})
    return skin, qc


def preview(skin: Image.Image, model: str = "classic") -> Image.Image:
    """转换出的皮肤按同一机位重新渲染，和模型原图并排对比用。"""
    return get_rig(skin.size[0] // 64, model).render(skin)
