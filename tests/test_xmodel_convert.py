"""跨模型实验转换器：皮肤 → 四视图/JSON → 皮肤 要能原样还原看得见的格子。"""

import io
import json

import numpy as np
from PIL import Image

from tools.xmodel import convert as C
from tools.xmodel import layout as L


def _random_skin(seed=0):
    rng = np.random.default_rng(seed)
    pal = rng.integers(20, 220, (12, 3))
    s = np.zeros((64, 64, 4), np.uint8)
    s[..., :3] = pal[rng.integers(0, 12, (64, 64))]
    s[..., 3] = 255
    s[:16, 32:, 3] = 0  # 外层透明
    s[32:48, :, 3] = 0
    s[48:, :16, 3] = 0
    s[48:, 48:, 3] = 0
    return Image.fromarray(s, "RGBA")


def _visible_diff(a, b, tol=0):
    va, vb = L.skin_to_views(a), L.skin_to_views(b)
    return sum(
        int(
            (
                np.abs(va[n][..., :3].astype(int) - vb[n][..., :3].astype(int)).max(-1)[
                    L.figure_mask(n)
                ]
                > tol
            ).sum()
        )
        for n, _ in L.VIEWS
    )


def test_sheet_roundtrip_with_shift_and_jpeg():
    skin = _random_skin()
    sheet = L.render_sheet(skin)
    big = Image.new("RGB", sheet.size, "white")
    big.paste(
        sheet.resize((int(sheet.width * 0.95), int(sheet.height * 0.97)), Image.LANCZOS), (25, 12)
    )
    buf = io.BytesIO()
    big.save(buf, "JPEG", quality=85)
    out, qc = C.convert_sheet(Image.open(buf))
    assert qc["ok"]
    assert _visible_diff(skin, out, tol=24) <= 10


def test_json_roundtrip():
    skin = _random_skin(1)
    v = L.skin_to_views(skin)
    pal, obj = {}, {}
    for name, w in L.VIEWS:
        m = L.figure_mask(name)
        obj[name.lower()] = [
            "".join(
                pal.setdefault(
                    "#%02X%02X%02X" % tuple(v[name][r, c, :3]), "abcdefghijklmnopqrstuvwx"[len(pal)]
                )
                if m[r, c]
                else "."
                for c in range(w)
            )
            for r in range(L.ROWS)
        ]
    obj["palette"] = {k: h for h, k in pal.items()}
    out, qc = C.convert_json("plan...\n```json\n" + json.dumps(obj) + "\n```")
    assert qc["ok"] and _visible_diff(skin, out) == 0


def test_json_garbage_is_a_failure():
    out, qc = C.convert_json("I can't help with that.")
    assert out is None and not qc["ok"]


def test_json_roundtrip_128():
    rng = np.random.default_rng(3)
    pal = rng.integers(20, 220, (20, 3))
    s = np.zeros((128, 128, 4), np.uint8)
    s[..., :3] = pal[rng.integers(0, 20, (128, 128))]
    s[..., 3] = 255
    s[:32, 64:, 3] = 0
    s[64:96, :, 3] = 0
    s[96:, :32, 3] = 0
    s[96:, 96:, 3] = 0
    skin = Image.fromarray(s, "RGBA")
    G = L.geo(2)
    v = G.skin_to_views(skin)
    keys = "abcdefghijklmnopqrstuvwx"
    pal_map, obj = {}, {}
    for name, w in G.VIEWS:
        m = G.figure_mask(name)
        obj[name.lower()] = [
            "".join(
                pal_map.setdefault("#%02X%02X%02X" % tuple(v[name][r, c, :3]), keys[len(pal_map)])
                if m[r, c]
                else "."
                for c in range(w)
            )
            for r in range(G.ROWS)
        ]
    obj["palette"] = {k: h for h, k in pal_map.items()}
    out, qc = C.convert_json(json.dumps(obj), k=2)
    assert qc["ok"] and out.size == (128, 128)
    vo = G.skin_to_views(out)
    for name, _ in G.VIEWS:
        m = G.figure_mask(name)
        assert (vo[name][..., :3][m] == v[name][..., :3][m]).all()


def test_sheet_roundtrip_128_big_head():
    """128 四视图：整体偏移缩放 + 头画大 1.25 倍 + JPEG。身体部分必须全对，头允许少量误差。"""
    rng = np.random.default_rng(5)
    pal = rng.integers(20, 220, (16, 3))
    s = np.zeros((128, 128, 4), np.uint8)
    s[..., :3] = pal[np.kron(rng.integers(0, 16, (64, 64)), np.ones((2, 2), int))]
    s[..., 3] = 255
    skin = Image.fromarray(s, "RGBA")
    G = L.geo(2)
    sheet = L.filled_sheet(skin, "test")
    for name, _w in G.VIEWS:  # 把每个头放大 1.25 倍（以左上角为原点）
        ox = G.view_origin_px(name)
        for px, py, pw, ph in G.PARTS[name]:
            if py:
                continue
            x0, y0, w, h = ox + px * G.CELL, G.Y0, pw * G.CELL, ph * G.CELL
            sheet.paste(
                sheet.crop((x0, y0, x0 + w, y0 + h)).resize(
                    (int(w * 1.25), int(h * 1.25)), Image.NEAREST
                ),
                (x0, y0),
            )
    W, H = sheet.size
    img = Image.new("RGB", (W, H), "white")
    img.paste(sheet.resize((int(W * 0.96), int(H * 0.98)), Image.LANCZOS), (20, 10))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    out, qc = C.convert_sheet(Image.open(buf), 2)
    va, vb = G.skin_to_views(skin), G.skin_to_views(out)
    body_bad = head_bad = 0
    for name, _w in G.VIEWS:
        m = G.figure_mask(name)
        d = np.abs(va[name][..., :3].astype(int) - vb[name][..., :3].astype(int)).max(-1) > 30
        body_bad += int((d & m)[24:].sum())  # 脖子以下 3 行之后（放大的头会盖住脖子下面几行）
        head_bad += int((d & m)[:16].sum())
    assert body_bad == 0
    assert head_bad < 0.15 * 16 * 16 * 4
