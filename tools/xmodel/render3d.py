"""固定机位的 Minecraft 人物渲染 + 逆映射（BLOCK 论文思路，arXiv 2603.03964）。

思路：生图模型不再画"摊平的四视图"，而是画一张固定角度的 3D 渲染（左右两格：
前斜侧、后斜侧）。因为机位、姿势、身体尺寸都是固定的，模板渲染时每个像素落在
皮肤的哪个格子（texel）是已知的 —— 这就是 ID 图。生成图对齐到模板后，按 ID 图
把像素颜色收回到皮肤格子里，就得到皮肤。

坐标：单位 = 64 皮肤的 1 像素。人物面朝 +z（朝向观看者），+y 向上，
人物的右手在 -x。正交投影（没有透视），默认站姿、手臂下垂。

左格（前斜侧）看到：正面、人物右侧（-x）、顶面。
右格（后斜侧）看到：背面、人物左侧（+x）、顶面。
两格合起来覆盖四肢和头的四个外侧面；内侧面（贴着身体/另一条腿）、底面始终看不见，
由 fill_hidden() 用相邻可见面的边缘颜色补。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# (名字, x0, x1, y0, y1, z0, z1, U, V) —— U,V 是该部件在 64×64 皮肤上的 UV 原点
BOXES = [
    ("head", -4, 4, 24, 32, -4, 4, 0, 0),
    ("body", -4, 4, 12, 24, -2, 2, 16, 16),
    ("arm_R", -8, -4, 12, 24, -2, 2, 40, 16),
    ("arm_L", 4, 8, 12, 24, -2, 2, 32, 48),
    ("leg_R", -4, 0, 0, 12, -2, 2, 0, 16),
    ("leg_L", 0, 4, 0, 12, -2, 2, 16, 48),
]

# slim（Alex）体型：手臂 3 像素宽，UV 布局按 w=3 排，其余与 classic 相同
BOXES_SLIM = [
    b if not b[0].startswith("arm") else (b[0], *((-7, -4) if b[0] == "arm_R" else (4, 7)), *b[3:])
    for b in BOXES
]


def boxes_for(model: str = "classic") -> list:
    if model not in ("classic", "slim"):
        raise ValueError(model)
    return BOXES_SLIM if model == "slim" else BOXES


FACES = ["right", "left", "bottom", "top", "back", "front"]  # 轴 0/1/2 × 负/正
SHADE = {"front": 0.94, "back": 0.94, "right": 0.8, "left": 0.8, "top": 1.0, "bottom": 0.7}


@dataclass
class Camera:
    yaw: float = 30.0  # 度：绕竖轴转，正值 = 从人物右前方（观看者左前方）看
    pitch: float = 20.0  # 度：俯视角
    ppu: float = 24.0  # 每单位多少屏幕像素
    W: int = 768  # 每格宽
    H: int = 1024  # 每格高


def _basis(yaw: float, pitch: float, back: bool):
    t, p = np.radians(yaw), np.radians(pitch)
    c = np.array([-np.sin(t) * np.cos(p), np.sin(p), np.cos(t) * np.cos(p)])  # 相机方向（指向相机）
    if back:  # 绕 y 转 180°：从人物左后方看
        c = np.array([-c[0], c[1], -c[2]])
    f = -c
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return f, r, u


def raycast(cam: Camera, back: bool, s: int = 1, boxes: list | None = None):
    """返回 (H,W) 的 box 编号（-1 = 背景）、face 编号、皮肤坐标 (tu, tv)（s 倍分辨率，整数）、
    以及格子内的小数位置 (fu, fv)∈[0,1)，用于只取格子中心的像素。"""
    f, r, u = _basis(cam.yaw, cam.pitch, back)
    center = np.array([0.0, 16.0, 0.0])
    jj, ii = np.meshgrid(np.arange(cam.W) + 0.5, np.arange(cam.H) + 0.5)
    o = (
        center[None, None]
        + ((jj - cam.W / 2) / cam.ppu)[..., None] * r
        - ((ii - cam.H / 2) / cam.ppu)[..., None] * u
        - 100 * f
    )
    best_t = np.full((cam.H, cam.W), np.inf)
    box_id = np.full((cam.H, cam.W), -1, int)
    face_id = np.full((cam.H, cam.W), -1, int)
    hit = np.zeros((cam.H, cam.W, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / f
    boxes = BOXES if boxes is None else boxes
    for b, (_n, x0, x1, y0, y1, z0, z1, _U, _V) in enumerate(boxes):
        lo, hi = np.array([x0, y0, z0], float), np.array([x1, y1, z1], float)
        t0 = (lo - o) * inv
        t1 = (hi - o) * inv
        tmin, tmax = np.minimum(t0, t1), np.maximum(t0, t1)
        tn = tmin.max(-1)
        tf = tmax.min(-1)
        ax = tmin.argmax(-1)
        ok = (tn <= tf) & (tn > 0) & (tn < best_t)
        best_t[ok] = tn[ok]
        box_id[ok] = b
        sign = np.where(f[ax] > 0, 0, 1)  # 射线朝 +ax 走 → 打到的是负面
        face_id[ok] = (ax * 2 + sign)[ok]
        hit[ok] = (o + tn[..., None] * f)[ok]
    tu = np.full(box_id.shape, -1.0)
    tv = np.full(box_id.shape, -1.0)
    for b, (_n, x0, x1, y0, y1, z0, z1, U, V) in enumerate(boxes):
        w, d = x1 - x0, z1 - z0
        x, y, z = hit[..., 0], hit[..., 1], hit[..., 2]
        m = box_id == b
        table = {
            "front": (U + d + (x - x0), V + d + (y1 - y)),
            "back": (U + 2 * d + w + (x1 - x), V + d + (y1 - y)),
            "right": (U + (z - z0), V + d + (y1 - y)),
            "left": (U + d + w + (z1 - z), V + d + (y1 - y)),
            "top": (U + d + (x - x0), V + (z - z0)),
            "bottom": (U + d + w + (x - x0), V + (z1 - z)),
        }
        for fi, fname in enumerate(FACES):
            mm = m & (face_id == fi)
            a, bb = table[fname]
            tu[mm], tv[mm] = a[mm], bb[mm]
    TU, TV = tu * s, tv * s
    iu = np.floor(TU - 1e-6 * np.sign(TU)).astype(int)
    iv = np.floor(TV - 1e-6 * np.sign(TV)).astype(int)
    return box_id, face_id, iu, iv, TU - iu, TV - iv


class Rig:
    """缓存两格的 ID 图。所有渲染、逆映射都基于它。"""

    def __init__(self, s: int = 1, cam: Camera | None = None, gap: int = 0, model: str = "classic"):
        self.s = s
        self.cam = cam or Camera()
        self.model = model
        self.boxes = boxes_for(model)
        self.panels = [raycast(self.cam, back, s, self.boxes) for back in (False, True)]

    @property
    def size(self):
        return 2 * self.cam.W, self.cam.H

    def render(
        self, skin: Image.Image, shade: bool = True, grid: bool = False, blank: tuple | None = None
    ) -> Image.Image:
        """渲染双格图。blank 给定时忽略皮肤颜色、整个人物涂成该灰色（做空白模板）。"""
        sk = np.array(skin.convert("RGBA")).astype(float) if skin is not None else None
        out = np.full((self.cam.H, 2 * self.cam.W, 3), 255.0)
        for k, (bid, fid, iu, iv, fu, fv) in enumerate(self.panels):
            m = bid >= 0
            if blank is not None:
                col = np.zeros(bid.shape + (3,))
                col[m] = blank
            else:
                col = np.zeros(bid.shape + (3,))
                col[m] = sk[iv[m], iu[m], :3]
            if shade:
                g = np.ones(bid.shape)
                for fi, fn in enumerate(FACES):
                    g[fid == fi] = SHADE[fn]
                col = np.clip(col * g[..., None], 0, 255)
            if grid:
                e = np.minimum(np.minimum(fu, 1 - fu), np.minimum(fv, 1 - fv))
                # 线宽按屏幕像素算：格子在屏幕上的大小因面而异，取 0.06 个格子
                line = m & (e < 0.06)
                col[line] = col[line] * 0.78
            panel = np.where(m[..., None], col, 255.0)
            out[:, k * self.cam.W : (k + 1) * self.cam.W] = panel
        return Image.fromarray(out.astype(np.uint8))

    def mask(self) -> np.ndarray:
        return np.concatenate([p[0] >= 0 for p in self.panels], axis=1)


def labelled(
    im: Image.Image,
    title: str | None,
    cam: Camera,
    notes=(
        "FRONT  (seen from front-right of the character)",
        "BACK  (seen from back-left of the character)",
    ),
) -> Image.Image:
    """在两格上方加小标题（不压到人物）。"""
    im = im.copy()
    d = ImageDraw.Draw(im)
    try:
        fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
        fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    except OSError:
        fb = fs = ImageFont.load_default()
    if title:
        d.text((30, 18), title, fill=(40, 40, 48), font=fb)
    for k, n in enumerate(notes):
        d.text((k * cam.W + 30, 60), n, fill=(110, 110, 125), font=fs)
    return im


if __name__ == "__main__":
    # 生成 R1 用的模板与示例图：
    #   python -m tools.xmodel.render3d template prompts/v1/template_render.png
    #   python -m tools.xmodel.render3d example <示例皮肤.png> <输出.png>
    #   加 --slim：用 slim（手臂 3 像素宽）体型
    import sys

    argv = sys.argv[1:]
    model = "slim" if "--slim" in argv else "classic"
    cmd, *args = [x for x in argv if x != "--slim"]
    rig = Rig(s=1, model=model)
    if cmd == "template":
        rig.render(None, blank=(226, 226, 232), grid=True).save(args[0])
    elif cmd == "example":
        rig.render(Image.open(args[0])).save(args[1])
    else:
        raise SystemExit(
            "用法：template <out.png> | example <skin.png> <out.png>   （加 --slim 用细手臂体型）"
        )
