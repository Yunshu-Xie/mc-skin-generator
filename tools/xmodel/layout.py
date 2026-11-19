"""四视图模板的几何，以及 皮肤 ↔ 四视图 的双向映射。

与 tools/skin_sheet.py 生成 template_64.png 时用的常数完全一致（那个脚本一导入就会执行，
所以这里单独抄一份常数，改模板时两边要一起改）。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

CELL = 20
W, H = 1536, 1024
VIEWS = [("FRONT", 16), ("RIGHT", 8), ("BACK", 16), ("LEFT", 8)]
GAP = 4
ROWS = 32
_TOTAL = sum(w for _, w in VIEWS) + GAP * (len(VIEWS) - 1)
X0 = (W - _TOTAL * CELL) // 2
Y0 = (H - ROWS * CELL) // 2 + 20

# 每个视角里身体部件占的格子（x, y, w, h），单位：格
PARTS = {
    "FRONT": [(4, 0, 8, 8), (4, 8, 8, 12), (0, 8, 4, 12), (12, 8, 4, 12), (4, 20, 4, 12), (8, 20, 4, 12)],
    "BACK": [(4, 0, 8, 8), (4, 8, 8, 12), (0, 8, 4, 12), (12, 8, 4, 12), (4, 20, 4, 12), (8, 20, 4, 12)],
    "RIGHT": [(0, 0, 8, 8), (2, 8, 4, 12), (2, 20, 4, 12)],
    "LEFT": [(0, 0, 8, 8), (2, 8, 4, 12), (2, 20, 4, 12)],
}

# 视角里的一块 ← 皮肤贴图上的一块：(皮肤 x, y, w, h, 视角里 dx, dy)
# 与 skin_sheet.py 的 filled() 相同（只取底层；外层由 filled() 叠加，这里反推时全部写进底层）
MAP = {
    "FRONT": [(8, 8, 8, 8, 4, 0), (20, 20, 8, 12, 4, 8), (44, 20, 4, 12, 0, 8),
              (36, 52, 4, 12, 12, 8), (4, 20, 4, 12, 4, 20), (20, 52, 4, 12, 8, 20)],
    "BACK": [(24, 8, 8, 8, 4, 0), (32, 20, 8, 12, 4, 8), (44, 52, 4, 12, 0, 8),
             (52, 20, 4, 12, 12, 8), (28, 52, 4, 12, 4, 20), (12, 20, 4, 12, 8, 20)],
    "RIGHT": [(0, 8, 8, 8, 0, 0), (40, 20, 4, 12, 2, 8), (0, 20, 4, 12, 2, 20)],
    "LEFT": [(16, 8, 8, 8, 0, 0), (40, 52, 4, 12, 2, 8), (24, 52, 4, 12, 2, 20)],
}
_OVER = {(8, 8): (40, 8), (24, 8): (56, 8), (0, 8): (32, 8), (16, 8): (48, 8),
         (20, 20): (20, 36), (32, 20): (32, 36), (44, 20): (44, 36), (52, 20): (52, 36),
         (40, 20): (40, 36), (36, 52): (52, 52), (44, 52): (60, 52), (40, 52): (56, 52),
         (4, 20): (4, 36), (12, 20): (12, 36), (0, 20): (0, 36),
         (20, 52): (4, 52), (28, 52): (12, 52), (24, 52): (8, 52)}


def view_origin_px(name: str) -> int:
    x = X0
    for n, w in VIEWS:
        if n == name:
            return x
        x += (w + GAP) * CELL
    raise KeyError(name)


def figure_mask(name: str) -> np.ndarray:
    """该视角 32×w 的布尔数组：哪些格属于人物。"""
    w = dict(VIEWS)[name]
    m = np.zeros((ROWS, w), bool)
    for x, y, pw, ph in PARTS[name]:
        m[y:y + ph, x:x + pw] = True
    return m


def figure_cells_px() -> list[tuple[str, int, int, float, float]]:
    """模板坐标系里所有人物格：(视角, 行, 列, 左上角 x, 左上角 y)。"""
    out = []
    for name, _w in VIEWS:
        ox = view_origin_px(name)
        m = figure_mask(name)
        for r, c in zip(*np.nonzero(m)):
            out.append((name, int(r), int(c), ox + c * CELL, Y0 + r * CELL))
    return out


# ---------------------------------------------------------------- 皮肤 → 四视图

def skin_to_views(skin: Image.Image) -> dict[str, np.ndarray]:
    """皮肤（含外层）→ 每个视角一个 RGBA 数组（32×w×4），人物外透明。"""
    t = skin.convert("RGBA")
    views = {}
    for name, w in VIEWS:
        cv = Image.new("RGBA", (w, ROWS), (0, 0, 0, 0))
        for sx, sy, pw, ph, dx, dy in MAP[name]:
            cv.alpha_composite(t.crop((sx, sy, sx + pw, sy + ph)), (dx, dy))
            if (sx, sy) in _OVER:
                ox, oy = _OVER[(sx, sy)]
                cv.alpha_composite(t.crop((ox, oy, ox + pw, oy + ph)), (dx, dy))
        views[name] = np.array(cv)
    return views


def render_sheet(skin: Image.Image, title: str = "") -> Image.Image:
    """把皮肤画回四视图（与模板同尺寸同位置），用作 Image 5 和画廊预览。"""
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    if title:
        d.text((X0, 40), title, fill=(40, 40, 48))
    for name, w in VIEWS:
        ox = view_origin_px(name)
        d.text((ox, Y0 - 30), name, fill=(40, 40, 48))
        v = Image.fromarray(skin_to_views(skin)[name])
        big = v.resize((w * CELL, ROWS * CELL), Image.NEAREST)
        im.paste(big, (ox, Y0), big)
    return im


# ---------------------------------------------------------------- 四视图 → 皮肤

def _mode(colors: list[tuple[int, int, int]]) -> tuple[int, int, int]:
    if not colors:
        return (128, 128, 128)
    vals, counts = np.unique(np.array(colors), axis=0, return_counts=True)
    return tuple(int(v) for v in vals[counts.argmax()])


def views_to_skin(views: dict[str, np.ndarray]) -> Image.Image:
    """四个视角（每格 RGB，uint8，32×w×3）→ 64×64 皮肤。

    看得见的面直接搬；看不见的面（头顶、底面、身体侧面、手脚内侧）按邻接边推断：
    顶面/底面用相邻那一行的众数色并把四条边接上，内侧面用外侧面镜像。外层全透明。
    """
    s = np.zeros((64, 64, 4), np.uint8)

    def put(x, y, block):
        h, w = block.shape[:2]
        s[y:y + h, x:x + w, :3] = block
        s[y:y + h, x:x + w, 3] = 255

    for name, _w in VIEWS:
        v = views[name]
        for sx, sy, pw, ph, dx, dy in MAP[name]:
            put(sx, sy, v[dy:dy + ph, dx:dx + pw])

    def rgb(x, y, w, h):
        return s[y:y + h, x:x + w, :3]

    # 手脚内侧 = 外侧镜像
    put(48, 20, rgb(40, 20, 4, 12)[:, ::-1])   # 右臂内侧
    put(32, 52, rgb(40, 52, 4, 12)[:, ::-1])   # 左臂内侧
    put(8, 20, rgb(0, 20, 4, 12)[:, ::-1])     # 右腿内侧
    put(16, 52, rgb(24, 52, 4, 12)[:, ::-1])   # 左腿内侧
    # 身体侧面：前半取正面边列，后半取背面边列
    side_r = np.concatenate([rgb(32, 20, 8, 12)[:, -1:].repeat(2, 1), rgb(20, 20, 8, 12)[:, :1].repeat(2, 1)], 1)
    side_l = np.concatenate([rgb(20, 20, 8, 12)[:, -1:].repeat(2, 1), rgb(32, 20, 8, 12)[:, :1].repeat(2, 1)], 1)
    put(16, 20, side_r)
    put(28, 20, side_l)

    def cap(top_xy, size, front, back, right, left, row):
        """顶面或底面：整体填相邻行众数，再把四条边接成相邻面的那一行。"""
        x, y = top_xy
        w, d = size
        edges = [front[row], back[row], right[row], left[row]]
        fill = _mode([tuple(c) for e in edges for c in e])
        blk = np.empty((d, w, 3), np.uint8)
        blk[:] = fill
        fr, bk = front[row], back[row][::-1]
        if row == 0:   # 顶面：下边接正面，上边接背面
            blk[-1], blk[0] = fr, bk
        else:          # 底面：上边接正面，下边接背面
            blk[0], blk[-1] = fr, bk
        put(x, y, blk)

    def faces(x, y, w, d, h):
        """标准方块布局：x,y 为该部件 UV 左上（顶面左侧那格），宽 w 深 d 高 h。"""
        right = rgb(x, y + d, d, h)
        front = rgb(x + d, y + d, w, h)
        left = rgb(x + d + w, y + d, d, h)
        back = rgb(x + 2 * d + w, y + d, w, h)
        return front, back, right, left

    for (x, y, w, d, h) in [(0, 0, 8, 8, 8), (16, 16, 8, 4, 12), (40, 16, 4, 4, 12),
                            (32, 48, 4, 4, 12), (0, 16, 4, 4, 12), (16, 48, 4, 4, 12)]:
        f, b, r, l = faces(x, y, w, d, h)
        cap((x + d, y), (w, d), f, b, r, l, 0)
        cap((x + d + w, y), (w, d), f, b, r, l, -1)
    return Image.fromarray(s, "RGBA")
