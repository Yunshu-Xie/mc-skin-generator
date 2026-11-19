"""提示词全文（与 prompts/v1/CANDIDATES.md 同步；改这里就要改那里）。

每个提示词 = 文字 + 按顺序发送的图片。图片用键名表示，由 run.py 换成实际文件：
  ref         目标角色参考图（Image 1）
  template    四视图空白模板          example     马里奥四视图示例
  template_uv 展开图模板              example_uv  马里奥展开图示例
  mario_art   马里奥原画
  round1      第一轮输出（I3 第二轮用） render      第一轮皮肤画回四视图（I3/T3 第二轮的 Image 5）

和 CANDIDATES.md 的两处差别（图像模型只能出图、不能先写字）：
  I2 的"写规划"改为"先想好、不要写进图里"；I3 第二轮的"列出三处差别"同理。
  文本轨 T2/T3 照原样要求写出来。
"""
from __future__ import annotations

TRACK = {"I0": "image", "I1": "image", "I2": "image", "I3": "image", "I4": "image",
         "T1": "text", "T2": "text", "T3": "text"}
OUTPUT = {"I0": "sheet", "I1": "sheet", "I2": "sheet", "I3": "sheet", "I4": "uv",
          "T1": "json", "T2": "json", "T3": "json"}
TWO_ROUNDS = {"I3", "T3"}

I0 = """我现在希望自己给 minecraft 制作一款皮肤，我会给你一张高清图片（Image 1），
请你将其降采样成一个马赛克图片，但这个降采样不是简单的直接降采样，降采样后
的马赛克图需要保留原有的风格，让人一眼就看出来是原始的形象，同时也不限制每
一个地方的颜色都和之前完全一致，只需要大致对应即可，无需追求色彩的严格一致，
但是要保证风格的严格一致。我同时给你了一个马里奥及其降采样后的示例（原画为
Image 4，结果为 Image 3），请你参照这个示例，将我的高清图片降采样。
尺寸采用 Java 版 64×64，画在 Image 2 的四视图模板上，保持模板的布局和格子。"""

HEAD = """You are designing a Minecraft Java Edition player skin (64×64 texture) for the
character in Image 1.

Image 2 is a blank skin sheet. It shows a figure from four sides — FRONT, RIGHT,
BACK, LEFT — on a grid where one cell is one pixel of the final skin.
Image 3 is the same sheet filled in for Mario. Image 4 is the Mario artwork
that Image 3 was made from."""

FILL = "Fill in Image 2 for the character in Image 1, the way Image 3 was filled in."

RULE1 = """1. Keep the sheet exactly as given: same canvas size, same four views, same
   positions, same grid, plain white background. No shadow, outline, border,
   text or extra figures."""

RULES_2_8 = """2. One flat colour per cell. No gradients, anti-aliasing, blur or dithering.
3. The grid fixes the proportions. The head is 8×8 cells and exactly as wide as
   the body. Do not enlarge the head.
4. The face is only 8×8 cells. Make the eyes dark enough to read, mirror the two
   eyes, and leave at least one light cell between separate dark features
   (eyes, brows, mouth) so they do not merge into one shape.
5. People recognise a skin by its costume and colour blocking, not by facial
   detail. Put the character's most distinctive elements — signature colours,
   outfit structure, accessories, emblems — on the body, arms and legs.
6. At most 24 colours in total. Colours only need to roughly match Image 1;
   the style must stay clean pixel art like Image 3.
7. Anything that sticks out of the body in Image 1 (halo, wings, a wide cape,
   tail, big hair) must be drawn inside the grid: a cape on the BACK view,
   a halo as a band on top of the head, and so on.
8. The four views show one character: colours and features must agree where
   two views meet."""

I1 = f"{HEAD}\n\n{FILL}\n\nRules\n{RULE1}\n{RULES_2_8}"

PLAN_IMAGE = """Before drawing, work out a short plan (do not write it in the image):
1. Rank the three visual elements that make this character recognisable from a
   distance, where the whole figure is only a few dozen pixels tall. Prefer
   costume, signature colours and accessories over facial detail.
2. Choose a palette of at most 24 colours and decide what each one is for.
3. For each of the four views, decide where each of the three elements goes.
Then fill in Image 2 following your plan and the rules below."""

PLAN_TEXT = """Before the JSON, write a short plan:
1. Rank the three visual elements that make this character recognisable from a
   distance, where the whole figure is only a few dozen pixels tall. Prefer
   costume, signature colours and accessories over facial detail.
2. Choose a palette of at most 24 colours and say what each one is for.
3. For each of the four views, say where each of the three elements goes.
Then write the JSON following your plan and the rules below."""

I2 = f"{HEAD}\n\n{PLAN_IMAGE}\n\nRules\n{RULE1}\n{RULES_2_8}"

I3_R2 = f"""Image 1 is the character. Image 2 is the skin sheet you made for it.
Image 3 and Image 4 are the Mario example from before.
Image 5 is that skin as it actually comes out — every cell read back from your
sheet and redrawn.

Find the three differences that most reduce how recognisable Image 5 is as the
character in Image 1 (do not write them in the image). Look at costume,
signature colours and accessories before facial detail. Then output a corrected
version of Image 2 that fixes them.

Rules
{RULE1}
{RULES_2_8}"""

I4 = f"""You are designing a Minecraft Java Edition player skin for the character in
Image 1. Output the skin texture itself, in the standard 64×64 Minecraft skin
layout.

Image 2 shows the layout drawn 16 times larger so the regions are readable:
each 16×16 block is one pixel of the skin. Grey regions are the base layer.
Blue regions marked "+" are the outer layer (hat, jacket, sleeves, trousers):
leave them white unless the character needs a second layer there.
Image 3 is Mario's skin in this layout. Image 4 is the Mario artwork that
Image 3 was made from.

Output a 1024×1024 image at the same scale as Image 2 — every skin pixel a flat
16×16 block — on white, with no labels and no grid lines.

Rules
{RULES_2_8}"""

JSON_RULE = """1. Do not draw an image. Output only JSON in this form:

{
  "palette": {"a": "#RRGGBB", "b": "#RRGGBB", ...},   // at most 24 keys
  "front": [32 strings, each 16 characters],
  "right": [32 strings, each 8 characters],
  "back":  [32 strings, each 16 characters],
  "left":  [32 strings, each 8 characters]
}

Each character is one cell, top row first. Use "." for cells outside the
figure (for example beside the head in the FRONT view). Rows and widths must
match the grid in Image 2 exactly."""

FILL_TEXT = "Write the sheet for the character in Image 1, the way Image 3 was filled in."

T1 = f"{HEAD}\n\n{FILL_TEXT}\n\nRules\n{JSON_RULE}\n{RULES_2_8}"
T2 = f"{HEAD}\n\n{PLAN_TEXT}\n\nRules\n{JSON_RULE}\n{RULES_2_8}"

T3_R2 = """Image 5 is the skin from your JSON, drawn on the sheet as it looks in the game.

List the three differences that most reduce how recognisable Image 5 is as the
character in Image 1. Look at costume, signature colours and accessories before
facial detail. Then output the corrected JSON, following all the rules from
before."""

STD_IMAGES = ["ref", "template", "example", "mario_art"]


def build(pid: str, rnd: int = 1) -> tuple[str, list[str]]:
    """返回 (提示词文字, 图片键列表)。T3 第二轮是对话续写，只返回新加的那条。"""
    if rnd == 2:
        if pid == "I3":
            return I3_R2, ["ref", "round1", "example", "mario_art", "render"]
        if pid == "T3":
            return T3_R2, ["render"]
        raise ValueError(f"{pid} has no round 2")
    table = {
        "I0": (I0, STD_IMAGES), "I1": (I1, STD_IMAGES), "I2": (I2, STD_IMAGES),
        "I3": (I1, STD_IMAGES),
        "I4": (I4, ["ref", "template_uv", "example_uv", "mario_art"]),
        "T1": (T1, STD_IMAGES), "T2": (T2, STD_IMAGES), "T3": (T1, STD_IMAGES),
    }
    return table[pid]
