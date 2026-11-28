"""提示词全文（唯一正本）。每个提示词 = 文字 + 按顺序发送的图片（键名由 run.py 换成实际文件）。

  ref                    目标角色参考图（Image 1）
  template_render(_slim) 固定机位的灰色 3D 模板（Image 2），由 render3d.py 生成
  example_render(_slim)  示例皮肤按同一机位的渲染图（Image 3）
  mario_art / example_art_slim  示例皮肤所依据的原画（Image 4）

R1：借 BLOCK（arXiv 2603.03964）的思路，让模型给固定机位的 3D 人物上色（左：前右斜侧；右：后左斜侧），
再由 convert3d 按已知机位把像素收回皮肤格子。R1S 是 slim（手臂 3 像素宽）体型版。

更早的四视图 / 展开图 / 接缝标注 / 盒子描述等提示词（I0–I4、T1–T3、U0P/U1P、S1A/S1B、S2、S3）
已从主分支删除，全文保存在 git 标签 archive/pre-cleanup-2026-11-28；演变过程见 docs/ROUTES.md。
"""

from __future__ import annotations

R1 = """Repaint the grey blocky figure in Image 2 as the character in Image 1, as a Minecraft
player skin seen in the game.

Image 2 is a fixed 3D render of the Minecraft player model, shown twice on a white
background: on the left, seen from the front-right; on the right, seen from the back-left.
Keep both figures exactly as they are: same boxes, size, position, camera angle, pose and
lighting. Only change the colours painted on the box surfaces. Nothing may stick out of the
boxes: no loose hair, cape, ears, weapons or effects, no shadow, text or background.

Paint it like a Minecraft skin. The faint grid on Image 2 shows the pixel size: each square
gets one flat colour, with no gradients or anti-aliasing (you may split a square into 2×2
for small details, and you need not keep the grid lines). The face (eyes, nose, mouth) is on
the front of the head only. The sides of the head show hair or helmet and an ear; the back
of the head shows the back of the hair, hood or helmet. Both views show the same character,
so colours agree where they meet, such as the top of the head and the shoulders.

Image 3 is an example: Mario's skin rendered in exactly this way, made from the art in
Image 4. Paint in the same way.

Image roles: Image 2 fixes the shape, camera and layout; Image 1 gives only the character's
look; Image 3 shows the painting style; Image 4 is for understanding only. If they conflict:
shape and camera first, then likeness, then style."""

# slim 版只改三处措辞：模板是细手臂、示例不再是马里奥、示例同样是细手臂。
# 示例皮肤来自开源 3D 皮肤预览库 skinview3d（MIT）的 slim 初音皮肤，Image 4 是初音官方插画
# （Piapro Character License，允许非商业使用）。
R1S = """Repaint the grey blocky figure in Image 2 as the character in Image 1, as a Minecraft
player skin seen in the game.

Image 2 is a fixed 3D render of the slim Minecraft player model (thin arms, 3 pixels wide), shown twice on a white
background: on the left, seen from the front-right; on the right, seen from the back-left.
Keep both figures exactly as they are: same boxes, size, position, camera angle, pose and
lighting. Only change the colours painted on the box surfaces. Nothing may stick out of the
boxes: no loose hair, cape, ears, weapons or effects, no shadow, text or background.

Paint it like a Minecraft skin. The faint grid on Image 2 shows the pixel size: each square
gets one flat colour, with no gradients or anti-aliasing (you may split a square into 2×2
for small details, and you need not keep the grid lines). The face (eyes, nose, mouth) is on
the front of the head only. The sides of the head show hair or helmet and an ear; the back
of the head shows the back of the hair, hood or helmet. Both views show the same character,
so colours agree where they meet, such as the top of the head and the shoulders.

Image 3 is an example: a character's skin rendered in exactly this way, also with thin
arms, made from the art in Image 4. Paint in the same way.

Image roles: Image 2 fixes the shape, camera and layout; Image 1 gives only the character's
look; Image 3 shows the painting style; Image 4 is for understanding only. If they conflict:
shape and camera first, then likeness, then style."""

TEXT = {"R1": R1, "R1S": R1S}
IMAGES = {
    "R1": ["ref", "template_render", "example_render", "mario_art"],
    "R1S": ["ref", "template_render_slim", "example_render_slim", "example_art_slim"],
}
OUTPUT = {"R1": "render", "R1S": "render"}
SCALE = {"R1": 2, "R1S": 2}  # 默认皮肤倍数（2 = 128×128）；配置 skin_scale 可改
SKIN_MODEL = {"R1S": "slim"}  # 其余为 classic


def build(pid: str) -> tuple[str, list[str]]:
    """返回 (提示词全文, 按顺序发送的图片键名)。"""
    return TEXT[pid], IMAGES[pid]
