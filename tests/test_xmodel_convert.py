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
    s[:16, 32:, 3] = 0          # 外层透明
    s[32:48, :, 3] = 0
    s[48:, :16, 3] = 0
    s[48:, 48:, 3] = 0
    return Image.fromarray(s, "RGBA")


def _visible_diff(a, b, tol=0):
    va, vb = L.skin_to_views(a), L.skin_to_views(b)
    return sum(int((np.abs(va[n][..., :3].astype(int) - vb[n][..., :3].astype(int)).max(-1)
                    [L.figure_mask(n)] > tol).sum()) for n, _ in L.VIEWS)


def test_sheet_roundtrip_with_shift_and_jpeg():
    skin = _random_skin()
    sheet = L.render_sheet(skin)
    big = Image.new("RGB", sheet.size, "white")
    big.paste(sheet.resize((int(sheet.width * 0.95), int(sheet.height * 0.97)), Image.LANCZOS), (25, 12))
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
        obj[name.lower()] = ["".join(
            pal.setdefault("#%02X%02X%02X" % tuple(v[name][r, c, :3]), "abcdefghijklmnopqrstuvwx"[len(pal)])
            if m[r, c] else "." for c in range(w)) for r in range(L.ROWS)]
    obj["palette"] = {k: h for h, k in pal.items()}
    out, qc = C.convert_json("plan...\n```json\n" + json.dumps(obj) + "\n```")
    assert qc["ok"] and _visible_diff(skin, out) == 0


def test_json_garbage_is_a_failure():
    out, qc = C.convert_json("I can't help with that.")
    assert out is None and not qc["ok"]
