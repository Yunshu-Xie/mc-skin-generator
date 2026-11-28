"""四视图模板的几何，以及 皮肤 ↔ 四视图 的双向映射。支持 64×64（s=1）和 128×128 高清（s=2）。

s=1 的常数与 tools/skin_sheet.py 生成 template_64.png 时完全一致（那个脚本一导入就会执行，
所以这里单独抄一份，改模板时两边要一起改）。s=2 时画布同样是 1536×1024，
每格 12px、格数翻倍（与 prompts/v1/template_128.png 一致）。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1536, 1024

# 64×64 下（s=1）的部件位置，单位：格。s=2 时全部乘 2。
_PARTS = {
    "FRONT": [
        (4, 0, 8, 8),
        (4, 8, 8, 12),
        (0, 8, 4, 12),
        (12, 8, 4, 12),
        (4, 20, 4, 12),
        (8, 20, 4, 12),
    ],
    "BACK": [
        (4, 0, 8, 8),
        (4, 8, 8, 12),
        (0, 8, 4, 12),
        (12, 8, 4, 12),
        (4, 20, 4, 12),
        (8, 20, 4, 12),
    ],
    "RIGHT": [(0, 0, 8, 8), (2, 8, 4, 12), (2, 20, 4, 12)],
    "LEFT": [(0, 0, 8, 8), (2, 8, 4, 12), (2, 20, 4, 12)],
}
# 视角里的一块 ← 皮肤贴图上的一块：(皮肤 x, y, w, h, 视角里 dx, dy)，
# 与 skin_sheet.py 的 filled() 相同
_MAP = {
    "FRONT": [
        (8, 8, 8, 8, 4, 0),
        (20, 20, 8, 12, 4, 8),
        (44, 20, 4, 12, 0, 8),
        (36, 52, 4, 12, 12, 8),
        (4, 20, 4, 12, 4, 20),
        (20, 52, 4, 12, 8, 20),
    ],
    "BACK": [
        (24, 8, 8, 8, 4, 0),
        (32, 20, 8, 12, 4, 8),
        (44, 52, 4, 12, 0, 8),
        (52, 20, 4, 12, 12, 8),
        (28, 52, 4, 12, 4, 20),
        (12, 20, 4, 12, 8, 20),
    ],
    "RIGHT": [(0, 8, 8, 8, 0, 0), (40, 20, 4, 12, 2, 8), (0, 20, 4, 12, 2, 20)],
    "LEFT": [(16, 8, 8, 8, 0, 0), (40, 52, 4, 12, 2, 8), (24, 52, 4, 12, 2, 20)],
}
_OVER = {
    (8, 8): (40, 8),
    (24, 8): (56, 8),
    (0, 8): (32, 8),
    (16, 8): (48, 8),
    (20, 20): (20, 36),
    (32, 20): (32, 36),
    (44, 20): (44, 36),
    (52, 20): (52, 36),
    (40, 20): (40, 36),
    (36, 52): (52, 52),
    (44, 52): (60, 52),
    (40, 52): (56, 52),
    (4, 20): (4, 36),
    (12, 20): (12, 36),
    (0, 20): (0, 36),
    (20, 52): (4, 52),
    (28, 52): (12, 52),
    (24, 52): (8, 52),
}
# 标准方块 UV：(x, y, 宽 w, 深 d, 高 h)
_BOXES = [
    (0, 0, 8, 8, 8),
    (16, 16, 8, 4, 12),
    (40, 16, 4, 4, 12),
    (32, 48, 4, 4, 12),
    (0, 16, 4, 4, 12),
    (16, 48, 4, 4, 12),
]


@dataclass(frozen=True)
class Geo:
    s: int  # 1 = 64×64，2 = 128×128
    CELL: int
    VIEWS: tuple
    GAP: int
    ROWS: int
    X0: int
    Y0: int
    SIZE: int  # 皮肤边长
    PARTS: dict
    MAP: dict
    OVER: dict
    BOXES: tuple

    # 便于按分辨率调用：G = geo(2); G.figure_mask("FRONT") …
    def figure_mask(self, name):
        return figure_mask(name, self.s)

    def figure_cells_px(self):
        return figure_cells_px(self.s)

    def view_origin_px(self, name):
        return view_origin_px(name, self.s)

    def skin_to_views(self, skin):
        return skin_to_views(skin)

    def views_to_skin(self, views):
        return views_to_skin(views, self.s)

    def render_sheet(self, skin, title=""):
        return render_sheet(skin, title)

    def blank_sheet(self, title=None):
        return blank_sheet(self.s, title)


@lru_cache(maxsize=None)
def geo(s: int = 1) -> Geo:
    cell = {1: 20, 2: 12}[s]  # 128 时每格 12px，人物比 64 版大一些、几乎占满画布
    views = (("FRONT", 16 * s), ("RIGHT", 8 * s), ("BACK", 16 * s), ("LEFT", 8 * s))
    gap = 4 * s
    rows = 32 * s
    total = sum(w for _, w in views) + gap * (len(views) - 1)
    k = lambda t: tuple(v * s for v in t)  # noqa: E731
    return Geo(
        s=s,
        CELL=cell,
        VIEWS=views,
        GAP=gap,
        ROWS=rows,
        X0=(W - total * cell) // 2,
        Y0=(H - rows * cell) // 2 + 20,
        SIZE=64 * s,
        PARTS={n: [k(p) for p in ps] for n, ps in _PARTS.items()},
        MAP={n: [k(p) for p in ps] for n, ps in _MAP.items()},
        OVER={k(a): k(b) for a, b in _OVER.items()},
        BOXES=tuple(k(b) for b in _BOXES),
    )


# 兼容旧代码：模块级常数 = 64×64
_G1 = geo(1)
CELL, VIEWS, GAP, ROWS, X0, Y0 = _G1.CELL, list(_G1.VIEWS), _G1.GAP, _G1.ROWS, _G1.X0, _G1.Y0
PARTS, MAP = _G1.PARTS, _G1.MAP


def scale_of(skin: Image.Image) -> int:
    return skin.width // 64


def view_origin_px(name: str, s: int = 1) -> int:
    g = geo(s)
    x = g.X0
    for n, w in g.VIEWS:
        if n == name:
            return x
        x += (w + g.GAP) * g.CELL
    raise KeyError(name)


def figure_mask(name: str, s: int = 1) -> np.ndarray:
    """该视角 rows×w 的布尔数组：哪些格属于人物。"""
    g = geo(s)
    w = dict(g.VIEWS)[name]
    m = np.zeros((g.ROWS, w), bool)
    for x, y, pw, ph in g.PARTS[name]:
        m[y : y + ph, x : x + pw] = True
    return m


def figure_cells_px(s: int = 1) -> list[tuple[str, int, int, float, float]]:
    """模板坐标系里所有人物格：(视角, 行, 列, 左上角 x, 左上角 y)。"""
    g = geo(s)
    out = []
    for name, _w in g.VIEWS:
        ox = view_origin_px(name, s)
        m = figure_mask(name, s)
        for r, c in zip(*np.nonzero(m)):
            out.append((name, int(r), int(c), ox + c * g.CELL, g.Y0 + r * g.CELL))
    return out


# ---------------------------------------------------------------- 模板


def _fonts():
    try:
        b = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        r = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        return ImageFont.truetype(b, 22), ImageFont.truetype(r, 13), ImageFont.truetype(b, 26)
    except OSError:
        f = ImageFont.load_default()
        return f, f, f


_BOX_NAMES = {"FRONT": "FRONT", "RIGHT": "RIGHT SIDE", "BACK": "BACK", "LEFT": "LEFT SIDE"}
_BOX_FOOT = (
    "Paint the surface of each box: one flat colour per cell, white background, keep this layout. "
    "Side squares show hair, ears, sides of clothes - never a face."
)


def blank_sheet(s: int = 1, title: str | None = None, style: str = "views") -> Image.Image:
    """空白四视图模板（s=1 时与 template_64.png 同一画法）。

    style="box"：把列名改成"盒子表面"的说法（RIGHT SIDE / LEFT SIDE，标出哪条边接 FRONT），
    去掉 "face points" 这种会诱导模型画侧面像的提示。格子位置与 "views" 完全相同。
    """
    g = geo(s)
    FL, FS, FT = _fonts()
    box = style == "box"
    hint = (
        {"RIGHT": "joins FRONT →", "LEFT": "← joins FRONT"}
        if box
        else {"RIGHT": "face points →", "LEFT": "← face points"}
    )
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    res = "64×64 Java" if s == 1 else f"{g.SIZE}×{g.SIZE} HD ({s}× layout)"
    d.text(
        (g.X0, 40),
        title or f"MINECRAFT SKIN SHEET  ·  {res}  ·  1 cell = 1 skin pixel",
        fill=(40, 40, 48),
        font=FT,
    )
    labels = {
        (4, 0, 8, 8): "HEAD",
        (4, 8, 8, 12): "BODY",
        (0, 8, 4, 12): "ARM",
        (12, 8, 4, 12): "ARM",
        (4, 20, 4, 12): "LEG",
        (8, 20, 4, 12): "LEG",
        (0, 0, 8, 8): "HEAD",
        (2, 8, 4, 12): "ARM",
        (2, 20, 4, 12): "LEG",
    }
    for name, _w in g.VIEWS:
        x = view_origin_px(name, s)
        d.text((x, g.Y0 - 50), _BOX_NAMES[name] if box else name, fill=(40, 40, 48), font=FL)
        if name in hint:
            d.text((x, g.Y0 - 22), hint[name], fill=(120, 120, 135), font=FS)
        for p1, p in zip(_PARTS[name], g.PARTS[name]):
            px, py, pw, ph = p
            x0, y0 = x + px * g.CELL, g.Y0 + py * g.CELL
            d.rectangle([x0, y0, x0 + pw * g.CELL, y0 + ph * g.CELL], fill=(244, 244, 247))
            for i in range(pw + 1):
                d.line(
                    [x0 + i * g.CELL, y0, x0 + i * g.CELL, y0 + ph * g.CELL], fill=(214, 214, 222)
                )
            for j in range(ph + 1):
                d.line(
                    [x0, y0 + j * g.CELL, x0 + pw * g.CELL, y0 + j * g.CELL], fill=(214, 214, 222)
                )
            d.rectangle(
                [x0, y0, x0 + pw * g.CELL, y0 + ph * g.CELL], outline=(120, 120, 135), width=2
            )
            if s > 1:
                continue  # 128 版格子太小，不写部件名
            lab = labels[p1] + (
                f" {pw}×{ph}" if p1 in ((4, 0, 8, 8), (4, 8, 8, 12), (0, 0, 8, 8)) else ""
            )
            d.text((x0 + 4, y0 + 3), lab, fill=(130, 130, 145), font=FS)
    d.text(
        (g.X0, g.Y0 + g.ROWS * g.CELL + 22),
        _BOX_FOOT
        if box
        else "Fill every cell with ONE flat colour. Keep exactly this layout, size and position. "
        "White background.",
        fill=(90, 90, 100),
        font=FS,
    )
    return im


# ---------------------------------------------------------------- 皮肤 → 四视图


def skin_to_views(skin: Image.Image) -> dict[str, np.ndarray]:
    """皮肤（含外层）→ 每个视角一个 RGBA 数组（rows×w×4），人物外透明。分辨率由皮肤宽度决定。"""
    s = scale_of(skin)
    g = geo(s)
    t = skin.convert("RGBA")
    views = {}
    for name, w in g.VIEWS:
        cv = Image.new("RGBA", (w, g.ROWS), (0, 0, 0, 0))
        for sx, sy, pw, ph, dx, dy in g.MAP[name]:
            cv.alpha_composite(t.crop((sx, sy, sx + pw, sy + ph)), (dx, dy))
            if (sx, sy) in g.OVER:
                ox, oy = g.OVER[(sx, sy)]
                cv.alpha_composite(t.crop((ox, oy, ox + pw, oy + ph)), (dx, dy))
        views[name] = np.array(cv)
    return views


def render_sheet(skin: Image.Image, title: str = "") -> Image.Image:
    """把皮肤画回四视图（与同分辨率模板同尺寸同位置），用作 Image 5 和画廊预览。"""
    s = scale_of(skin)
    g = geo(s)
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    if title:
        d.text((g.X0, 40), title, fill=(40, 40, 48))
    views = skin_to_views(skin)
    for name, w in g.VIEWS:
        ox = view_origin_px(name, s)
        d.text((ox, g.Y0 - 30), name, fill=(40, 40, 48))
        v = Image.fromarray(views[name])
        big = v.resize((w * g.CELL, g.ROWS * g.CELL), Image.NEAREST)
        im.paste(big, (ox, g.Y0), big)
    return im


def filled_sheet(skin: Image.Image, title: str, style: str = "views") -> Image.Image:
    """示例图：空白模板上填好皮肤（等同 skin_sheet.py 的 filled()）。"""
    s = scale_of(skin)
    g = geo(s)
    im = blank_sheet(s, style=style)
    views = skin_to_views(skin)
    for name, w in g.VIEWS:
        ox = view_origin_px(name, s)
        big = Image.fromarray(views[name]).resize((w * g.CELL, g.ROWS * g.CELL), Image.NEAREST)
        im.paste(big, (ox, g.Y0), big)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 90], fill=(255, 255, 255))
    d.text((g.X0, 40), title, fill=(40, 40, 48), font=_fonts()[2])
    return im


# ---------------------------------------------------------------- 四视图 → 皮肤


def _mode(colors: list[tuple[int, int, int]]) -> tuple[int, int, int]:
    if not colors:
        return (128, 128, 128)
    vals, counts = np.unique(np.array(colors), axis=0, return_counts=True)
    return tuple(int(v) for v in vals[counts.argmax()])


def views_to_skin(views: dict[str, np.ndarray], s: int | None = None) -> Image.Image:
    """四个视角（每格 RGB，uint8，rows×w×3）→ 皮肤。分辨率由视角大小推出。

    看得见的面直接搬；看不见的面（头顶、底面、身体侧面、手脚内侧）按邻接边推断：
    顶面/底面用相邻那一行的众数色并把四条边接上，内侧面用外侧面镜像。外层全透明。
    """
    s = s or views["FRONT"].shape[1] // 16
    g = geo(s)
    n = g.SIZE
    sk = np.zeros((n, n, 4), np.uint8)

    def put(x, y, block):
        h, w = block.shape[:2]
        sk[y : y + h, x : x + w, :3] = block
        sk[y : y + h, x : x + w, 3] = 255

    for name, _w in g.VIEWS:
        v = views[name]
        for sx, sy, pw, ph, dx, dy in g.MAP[name]:
            put(sx, sy, v[dy : dy + ph, dx : dx + pw])

    def rgb(x, y, w, h):
        return sk[y : y + h, x : x + w, :3]

    def faces(x, y, w, d, h):
        right = rgb(x, y + d, d, h)
        front = rgb(x + d, y + d, w, h)
        left = rgb(x + d + w, y + d, d, h)
        back = rgb(x + 2 * d + w, y + d, w, h)
        return front, back, right, left

    head, body, rarm, larm, rleg, lleg = g.BOXES
    # 手脚内侧 = 外侧镜像
    for (x, y, w, d, h), outer_is_right in (
        (rarm, True),
        (larm, False),
        (rleg, True),
        (lleg, False),
    ):
        out_x = x if outer_is_right else x + d + w
        in_x = x + d + w if outer_is_right else x
        put(in_x, y + d, rgb(out_x, y + d, d, h)[:, ::-1])
    # 身体侧面：前半取正面边列，后半取背面边列
    x, y, w, d, h = body
    f, b = rgb(x + d, y + d, w, h), rgb(x + 2 * d + w, y + d, w, h)
    half = d // 2
    put(x, y + d, np.concatenate([b[:, -1:].repeat(half, 1), f[:, :1].repeat(d - half, 1)], 1))
    put(
        x + d + w,
        y + d,
        np.concatenate([f[:, -1:].repeat(d - half, 1), b[:, :1].repeat(half, 1)], 1),
    )

    def cap(xy, size, front, back, right, left, row):
        x, y = xy
        w, d = size
        edges = [front[row], back[row], right[row], left[row]]
        fill = _mode([tuple(c) for e in edges for c in e])
        blk = np.empty((d, w, 3), np.uint8)
        blk[:] = fill
        fr, bk = front[row], back[row][::-1]
        if row == 0:
            blk[-1], blk[0] = fr, bk
        else:
            blk[0], blk[-1] = fr, bk
        put(x, y, blk)

    for x, y, w, d, h in g.BOXES:
        f, b, r, lf = faces(x, y, w, d, h)
        cap((x + d, y), (w, d), f, b, r, lf, 0)
        cap((x + d + w, y), (w, d), f, b, r, lf, -1)
    return Image.fromarray(sk, "RGBA")


# ---------------------------------------------------------------- 展开图（UV）模板

UV_CELL = 16
# 每个部件：名字, 底层起点, 外层起点, 宽 w, 深 d, 高 h（64 单位）。R/L = 角色自己的右/左。
UV_PARTS = [
    ("HEAD", (0, 0), (32, 0), 8, 8, 8),
    ("BODY", (16, 16), (16, 32), 8, 4, 12),
    ("R ARM", (40, 16), (40, 32), 4, 4, 12),
    ("L ARM", (32, 48), (48, 48), 4, 4, 12),
    ("R LEG", (0, 16), (0, 32), 4, 4, 12),
    ("L LEG", (16, 48), (0, 48), 4, 4, 12),
]


def uv_faces(s: int = 1):
    """展开图上每个面：(部件, 面名, 是否外层, x, y, w, h)，单位：格（分辨率 s）。

    一行四个侧面的顺序是 RIGHT | FRONT | LEFT | BACK，相邻两个面在方块上共用一条棱。
    """
    out = []
    for name, base, over, w, d, h in UV_PARTS:
        for (bx, by), is_over in ((base, False), (over, True)):
            faces = [
                ("TOP", bx + d, by, w, d),
                ("BOTTOM", bx + d + w, by, w, d),
                ("RIGHT", bx, by + d, d, h),
                ("FRONT", bx + d, by + d, w, h),
                ("LEFT", bx + d + w, by + d, d, h),
                ("BACK", bx + 2 * d + w, by + d, w, h),
            ]
            for f, x, y, fw, fh in faces:
                out.append((name, f, is_over, x * s, y * s, fw * s, fh * s))
    return out


def uv_template(s: int = 2, skin: Image.Image | None = None, labels: bool = True) -> Image.Image:
    """空白展开图模板（skin=None）或示例（把 skin 填进去；外层透明处留白）。

    画布 = 64·s·16 px：1 格 = 16 px = 皮肤上 1 像素。底层浅灰，外层浅蓝并标 "+"。
    皮肤分辨率低于 s 时按最近邻放大（例：64 的皮肤画在 128 模板上，每个像素占 2×2 格）。
    """
    n = 64 * s
    C = UV_CELL
    im = Image.new("RGB", (n * C, n * C), (255, 255, 255))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 9 + 4 * s)
    except OSError:
        font = ImageFont.load_default()
    tex = None
    if skin is not None:
        tex = np.array(skin.convert("RGBA").resize((n, n), Image.NEAREST))
    for part, face, over, x, y, w, h in uv_faces(s):
        x0, y0 = x * C, y * C
        if tex is None:
            d.rectangle(
                [x0, y0, (x + w) * C - 1, (y + h) * C - 1],
                fill=(225, 236, 252) if over else (240, 240, 244),
            )
        else:
            blk = tex[y : y + h, x : x + w]
            for j in range(h):
                for i in range(w):
                    r, g, b, a = blk[j, i]
                    if a > 127:
                        d.rectangle(
                            [(x + i) * C, (y + j) * C, (x + i + 1) * C - 1, (y + j + 1) * C - 1],
                            fill=(int(r), int(g), int(b)),
                        )
        if tex is None:
            for i in range(w + 1):
                d.line([(x + i) * C, y0, (x + i) * C, (y + h) * C], fill=(218, 218, 228))
            for j in range(h + 1):
                d.line([x0, (y + j) * C, (x + w) * C, (y + j) * C], fill=(218, 218, 228))
        d.rectangle([x0, y0, (x + w) * C - 1, (y + h) * C - 1], outline=(110, 110, 130), width=2)
        if labels and tex is None:
            lab = f"{'+' if over else ''}{part} {face}"
            for size in (9 + 4 * s, 8 + 3 * s, 7 + 2 * s):  # 窄的面用小一号字
                try:
                    f2 = ImageFont.truetype(
                        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size
                    )
                except OSError:
                    f2 = font
                if d.textlength(lab, font=f2) < w * C - 6:
                    d.text((x0 + 3, y0 + 3), lab, fill=(105, 105, 125), font=f2)
                    break
    return im


# ---------------------------------------------------------------- 带接缝标注的四视图（2026-11-28）
# 同色细条 = 身体上同一条棱：模型应让图案跨过同色条连续。细条只画在格子外侧 3 px，
# 转换器只读格子中间一半的像素，所以模型照抄细条也不影响取色。
SEAM_COLOURS = {
    "R_front": (228, 40, 40),
    "R_back": (245, 150, 20),
    "L_front": (40, 90, 230),
    "L_back": (30, 170, 70),
}


def _seam_strips(s: int):
    """返回 [(颜色键, x0, y0, x1, y1)]，单位像素。"""
    g = geo(s)
    C, Y0 = g.CELL, g.Y0
    t = 3  # 细条宽度（像素）
    out = []

    def vstrip(key, view, col_edge, side, rows):
        """在视角 view 的第 col_edge 条竖线（格边）外侧画细条；side=-1 画在左侧，+1 画在右侧。"""
        x = view_origin_px(view, s) + col_edge * C
        x0, x1 = (x - t, x) if side < 0 else (x, x + t)
        out.append((key, x0, Y0 + rows[0] * C, x1, Y0 + rows[1] * C))

    k = s
    head, arm, leg = (0, 8 * k), (8 * k, 20 * k), (20 * k, 32 * k)
    # FRONT：观者左侧 = 角色右侧 → 接 RIGHT 视角的右边缘
    vstrip("R_front", "FRONT", 4 * k, -1, head)
    vstrip("R_front", "FRONT", 0, -1, arm)  # noqa: E702
    vstrip("R_front", "FRONT", 4 * k, -1, leg)
    vstrip("L_front", "FRONT", 12 * k, +1, head)
    vstrip("L_front", "FRONT", 16 * k, +1, arm)  # noqa: E702
    vstrip("L_front", "FRONT", 12 * k, +1, leg)
    # BACK：观者右侧 = 角色右侧 → 接 RIGHT 视角的左边缘；观者左侧 = 角色左侧
    vstrip("R_back", "BACK", 12 * k, +1, head)
    vstrip("R_back", "BACK", 16 * k, +1, arm)  # noqa: E702
    vstrip("R_back", "BACK", 12 * k, +1, leg)
    vstrip("L_back", "BACK", 4 * k, -1, head)
    vstrip("L_back", "BACK", 0, -1, arm)  # noqa: E702
    vstrip("L_back", "BACK", 4 * k, -1, leg)
    # RIGHT（脸朝右）：右边缘接 FRONT，左边缘接 BACK
    vstrip("R_front", "RIGHT", 8 * k, +1, head)
    vstrip("R_front", "RIGHT", 6 * k, +1, (8 * k, 32 * k))  # noqa: E702
    vstrip("R_back", "RIGHT", 0, -1, head)
    vstrip("R_back", "RIGHT", 2 * k, -1, (8 * k, 32 * k))  # noqa: E702
    # LEFT（脸朝左）：左边缘接 FRONT，右边缘接 BACK
    vstrip("L_front", "LEFT", 0, -1, head)
    vstrip("L_front", "LEFT", 2 * k, -1, (8 * k, 32 * k))  # noqa: E702
    vstrip("L_back", "LEFT", 8 * k, +1, head)
    vstrip("L_back", "LEFT", 6 * k, +1, (8 * k, 32 * k))  # noqa: E702
    return out


def _arrow(d, x0, x1, y, colour, width=6):
    d.line([x0, y, x1, y], fill=colour, width=width)
    h = 14 if x1 > x0 else -14
    d.polygon([(x1 + h, y), (x1 - h * 0.2, y - 12), (x1 - h * 0.2, y + 12)], fill=colour)


def marked_sheet(
    s: int = 2, skin: Image.Image | None = None, title: str | None = None
) -> Image.Image:
    """带接缝色条和朝向箭头的四视图模板；给 skin 时画成示例（格子里填好皮肤）。"""
    g = geo(s)
    im = blank_sheet(s, title) if skin is None else filled_sheet(skin, title or "WORKED EXAMPLE")
    d = ImageDraw.Draw(im)
    for key, x0, y0, x1, y1 in _seam_strips(s):
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=SEAM_COLOURS[key])
    FL, FS, _ = _fonts()
    # 侧视图上方的大箭头：指向脸的一侧（= 与 FRONT 相接的一侧）
    for view, rightward in (("RIGHT", True), ("LEFT", False)):
        ox = view_origin_px(view, s)
        w = dict(g.VIEWS)[view] * g.CELL
        y = g.Y0 - 38
        if rightward:
            _arrow(d, ox + w * 0.50, ox + w * 0.92, y, (60, 60, 70))
        else:
            _arrow(d, ox + w * 0.92, ox + w * 0.50, y, (60, 60, 70))
    # 图例
    y = g.Y0 + g.ROWS * g.CELL + 44
    d.text(
        (g.X0, y),
        "Same-colour strips mark the same corner of the body: the pattern must run on across them.",
        fill=(60, 60, 70),
        font=FS,
    )
    x = g.X0
    for key, lab in (
        ("R_front", "front/right corner"),
        ("R_back", "back/right corner"),
        ("L_front", "front/left corner"),
        ("L_back", "back/left corner"),
    ):
        d.rectangle([x, y + 22, x + 30, y + 32], fill=SEAM_COLOURS[key])
        d.text((x + 36, y + 19), lab, fill=(90, 90, 100), font=FS)
        x += 230
    return im
