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


# ---------------------------------------------------------------- 128×128（高清 2 倍布局）
# 只改分辨率相关的字句；示例（Image 3）仍是 64 版马里奥（没有现成的 128 版示例），提示词里如实说明。

HEAD_128 = """You are designing a Minecraft Java Edition player skin for the character in
Image 1, at 128×128 — the high-resolution (HD) skin format, where every body part
has twice as many pixels in each direction as a standard 64×64 skin.

Image 2 is a blank 128×128 skin sheet. It shows a figure from four sides — FRONT,
RIGHT, BACK, LEFT — on a grid where one cell is one pixel of the final skin.
Image 3 is the standard 64×64 version of this sheet, filled in for Mario. Image 4
is the Mario artwork that Image 3 was made from. Your sheet has twice the
resolution of Image 3: use the extra cells for finer detail, not just bigger blocks."""

JSON_RULE_128 = (JSON_RULE.replace("[32 strings, each 16 characters]", "[64 strings, each 32 characters]")
                 .replace("[32 strings, each 8 characters]", "[64 strings, each 16 characters]"))
RULES_2_8_128 = (RULES_2_8.replace("The head is 8×8 cells", "The head is 16×16 cells")
                 .replace("The face is only 8×8 cells", "The face is only 16×16 cells"))
T1_128 = f"{HEAD_128}\n\n{FILL_TEXT}\n\nRules\n{JSON_RULE_128}\n{RULES_2_8_128}"

STD_IMAGES_128 = ["ref", "template_128", "example", "mario_art"]


# 同学原版提示词（I0 的前六行，一字不改）+ 文本模型必需的最少格式说明。
# 不加任何规则（不限色数、不要求平涂、不规定脸怎么画），用来和 T1 对比"规则"本身的作用。
FRIEND_ORIGINAL = I0.rsplit("\n", 1)[0]
F0_128 = f"""{FRIEND_ORIGINAL}

尺寸采用 128×128 高清皮肤（每个部位的像素是标准 64×64 皮肤的两倍），按 Image 2 的四视图
模板来画，保持模板的布局和格子：一格就是皮肤上的一个像素。Image 3 是 64×64 的示例，你的
分辨率是它的两倍。

你没法直接输出图片，所以请用下面的 JSON 写出每一格的颜色：

{{
  "palette": {{"a": "#RRGGBB", "b": "#RRGGBB", ...}},
  "front": [64 strings, each 32 characters],
  "right": [64 strings, each 16 characters],
  "back":  [64 strings, each 32 characters],
  "left":  [64 strings, each 16 characters]
}}

每个字符代表一格，从最上面一行开始；人物以外的格子（比如 FRONT 里头部两侧）用 "."。
行数和宽度必须与 Image 2 的格子完全一致。"""


# ---------------------------------------------------------------- 128 · 派蒙示例版（2026-11-25 起）
# 128 组的示例换成同学 GPT 画、转换后的 128 派蒙皮肤（素材库里唯一真正按 128 设计的皮肤），
# Image 4 换成派蒙官方立绘。派蒙因此退出测试集。上面以 Mario 64 为示例的 T1/F0 (k=2) 保留，
# 用于复现 11-22/11-24 两轮。
#   T1P / F0P：文本模型写 JSON；I1P / I0P：画图模型直接在 128 模板上画。
STD_IMAGES_128P = ["ref", "template_128", "example_128", "paimon_art"]

HEAD_128P = """You are designing a Minecraft Java Edition player skin for the character in
Image 1, at 128×128 — the high-resolution (HD) skin format, where every body part
has twice as many pixels in each direction as a standard 64×64 skin.

Image 2 is a blank 128×128 skin sheet. It shows a figure from four sides — FRONT,
RIGHT, BACK, LEFT — on a grid where one cell is one pixel of the final skin.
Image 3 is the same sheet filled in for Paimon. Image 4 is the Paimon artwork
that Image 3 was made from."""

FILL_128P = "Fill in Image 2 for the character in Image 1, the way Image 3 was filled in."
RULE1_128P = RULE1
T1P = f"{HEAD_128P}\n\n{FILL_TEXT}\n\nRules\n{JSON_RULE_128}\n{RULES_2_8_128}"
# 规则 6 的 24 色上限与派蒙示例（39 色）矛盾，派蒙版放宽到 40 色，其余规则不变
RULES_2_8_128P = RULES_2_8_128.replace("At most 24 colours in total", "At most 40 colours in total")
T1P = f"{HEAD_128P}\n\n{FILL_TEXT}\n\nRules\n{JSON_RULE_128.replace('at most 24 keys', 'at most 40 keys')}\n{RULES_2_8_128P}"
I1P = f"{HEAD_128P}\n\n{FILL_128P}\n\nRules\n{RULE1_128P}\n{RULES_2_8_128P}"

FRIEND_ORIGINAL_P = FRIEND_ORIGINAL.replace("马里奥", "派蒙")
_SIZE_128P = """尺寸采用 128×128 高清皮肤（每个部位的像素是标准 64×64 皮肤的两倍），画在 Image 2 的四视图
模板上，保持模板的布局和格子：一格就是皮肤上的一个像素。"""
I0P = f"{FRIEND_ORIGINAL_P}\n{_SIZE_128P}"
F0P = f"""{FRIEND_ORIGINAL_P}

{_SIZE_128P}

你没法直接输出图片，所以请用下面的 JSON 写出每一格的颜色：

{{
  "palette": {{"a": "#RRGGBB", "b": "#RRGGBB", ...}},
  "front": [64 strings, each 32 characters],
  "right": [64 strings, each 16 characters],
  "back":  [64 strings, each 32 characters],
  "left":  [64 strings, each 16 characters]
}}

每个字符代表一格，从最上面一行开始；人物以外的格子（比如 FRONT 里头部两侧）用 "."。
行数和宽度必须与 Image 2 的格子完全一致。"""

TRACK.update({"I0P": "image", "I1P": "image", "T1P": "text", "F0P": "text"})
OUTPUT.update({"I0P": "sheet", "I1P": "sheet", "T1P": "json", "F0P": "json"})
SCALE = {"I0P": 2, "I1P": 2, "T1P": 2, "F0P": 2}      # 这些提示词固定 128


def build_k(pid: str, rnd: int = 1, k: int = 1) -> tuple[str, list[str]]:
    """带分辨率的版本：k=1 同 build()；k=2 目前只有 T1。"""
    if k == 1:
        return build(pid, rnd)
    if (pid, rnd, k) == ("T1", 1, 2):
        return T1_128, STD_IMAGES_128
    if (pid, rnd, k) == ("F0", 1, 2):
        return F0_128, STD_IMAGES_128
    table = {"T1P": T1P, "F0P": F0P, "I1P": I1P, "I0P": I0P}
    if rnd == 1 and k == 2 and pid in table:
        return table[pid], STD_IMAGES_128P
    raise NotImplementedError(f"{pid} round {rnd} at 128×128")
