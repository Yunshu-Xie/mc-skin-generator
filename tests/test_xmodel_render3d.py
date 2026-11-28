"""固定机位渲染 ↔ 皮肤 的往返测试（不依赖任何版权皮肤：用随机色块皮肤）。"""

import numpy as np
from PIL import Image

from tools.xmodel.convert3d import _face_regions, convert_render
from tools.xmodel.render3d import Rig


def _random_skin(s: int, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    a = np.zeros((64 * s, 64 * s, 4), np.uint8)
    for faces in _face_regions(s).values():
        for x, y, w, h in faces.values():
            # 2×2（s=1）/ 4×4（s=2）的色块，避免相邻格同色太多也避免纯噪声
            blk = rng.integers(20, 230, size=(h // s + 1, w // s + 1, 3), dtype=np.uint8)
            a[y : y + h, x : x + w, :3] = np.kron(blk, np.ones((s, s, 1), np.uint8))[:h, :w]
            a[y : y + h, x : x + w, 3] = 255
    return Image.fromarray(a)


def _check(s: int, im_fn=lambda im: im, max_wrong=0.01):
    rig = Rig(s=s)
    skin = _random_skin(s)
    out, qc, known = convert_render(im_fn(rig.render(skin)), rig)
    a = np.array(skin).astype(int)
    b = np.array(out).astype(int)
    vis = known & (a[..., 3] > 0)
    wrong = (np.abs(a[..., :3] - b[..., :3]).max(-1) > 12)[vis].mean()
    assert qc["iou_min"] > 0.97, qc
    assert 0.6 < qc["visible_frac"] < 0.75, qc
    assert wrong <= max_wrong, wrong


def test_roundtrip_64():
    _check(1)


def test_roundtrip_128():
    _check(2)


def test_roundtrip_rescaled_and_resized():
    def perturb(im):
        W, H = im.size
        big = Image.new("RGB", (W, H), "white")
        sm = im.resize((int(W * 0.95), int(H * 0.95)), Image.BILINEAR)
        big.paste(sm, (int(W * 0.025) + 15, int(H * 0.025) - 10))
        return big.resize((2048, 1366), Image.BILINEAR)

    _check(1, perturb, max_wrong=0.02)
