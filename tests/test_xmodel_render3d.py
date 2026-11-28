"""固定机位渲染 ↔ 皮肤 的往返测试（不依赖任何版权皮肤：用随机色块皮肤）。"""

import numpy as np
from PIL import Image

from tools.xmodel.convert3d import _face_regions, convert_render
from tools.xmodel.render3d import Rig


def _random_skin(s: int, seed: int = 0, model: str = "classic") -> Image.Image:
    rng = np.random.default_rng(seed)
    a = np.zeros((64 * s, 64 * s, 4), np.uint8)
    for faces in _face_regions(s, model).values():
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


def test_partially_hidden_faces_are_filled_from_their_own_face():
    """头比身体厚，固定机位下会挡住身体正面最上面一排。这类格子必须从同一面补色，
    不能留成黑色（曾导致游戏里脖子上一道黑线）。每个面涂一种颜色，转换后每个
    部分可见的面都应该整面同色。"""
    s = 2
    rig = Rig(s=s)
    rng = np.random.default_rng(1)
    a = np.zeros((64 * s, 64 * s, 4), np.uint8)
    colours = {}
    for part, faces in _face_regions(s).items():
        for name, (x, y, w, h) in faces.items():
            c = rng.integers(40, 220, size=3)
            a[y : y + h, x : x + w, :3] = c
            a[y : y + h, x : x + w, 3] = 255
            colours[(part, name)] = c
    out, _qc, known = convert_render(rig.render(Image.fromarray(a)), rig)
    b = np.array(out).astype(int)
    checked = 0
    for (part, name), c in colours.items():
        x, y, w, h = _face_regions(s)[part][name]
        k = known[y : y + h, x : x + w]
        if k.any() and not k.all():
            err = np.abs(b[y : y + h, x : x + w, :3] - c).max()
            assert err <= 12, (part, name, err)
            checked += 1
    assert checked >= 4  # 身体正/背面、手臂、腿侧面都有部分被挡住的情况


def test_render_outputs_128_with_64_companion(tmp_path):
    """3D 渲染路线：默认存 128 皮肤并附带 64 版；skin_scale=1 时主皮肤就是 64。"""
    from tools.xmodel import run

    skin = _random_skin(2)
    raw = Rig(s=2).render(skin)
    s128, _ = run._save_outputs(tmp_path, "a", "render", raw, 2)
    assert s128.size == (128, 128)
    assert Image.open(tmp_path / "a_skin64.png").size == (64, 64)
    s64, _ = run._save_outputs(tmp_path, "b", "render", raw, 1)
    assert s64.size == (64, 64)
    assert not (tmp_path / "b_skin64.png").exists()
    assert run.skin_scale({"skin_scale": 1}, "R1") == 1
    assert run.skin_scale({}, "R1") == 2
    assert run.skin_scale({"skin_scale": 1}, "S1A") == 2  # 四视图的倍数由提示词决定，不受影响


def test_roundtrip_slim():
    """slim 体型（手臂 3 像素宽）：渲染再转回，可见格子全部还原；手臂多出的那一列保持透明。"""
    for s in (1, 2):
        rig = Rig(s=s, model="slim")
        skin = _random_skin(s, model="slim")
        out, qc, known = convert_render(rig.render(skin), rig)
        a = np.array(skin).astype(int)
        b = np.array(out).astype(int)
        vis = known & (a[..., 3] > 0)
        assert qc["iou_min"] > 0.97
        assert (np.abs(a[..., :3] - b[..., :3]).max(-1) > 12)[vis].mean() <= 0.01
        # slim 右臂背面右边那一列（64 坐标 x=54..55, y=20..31）不属于任何面，必须透明
        assert (b[20 * s : 32 * s, 54 * s : 56 * s, 3] == 0).all()


def test_character_notes_appended_only_when_given():
    from tools.xmodel import run

    assert run.with_notes("P", {}, "a") == "P"
    assert run.with_notes("P", {"character_notes": {"b": "x"}}, "a") == "P"
    assert run.with_notes("P", {"character_notes": {"a": " white beret "}}, "a").endswith(
        "Character notes (must be kept): white beret"
    )
