"""提示词全文（唯一正本）。v1 的 I0–I4、T1–T3 与 prompts/v1/CANDIDATES.md 同步；
之后加入的提示词只在这里有全文，CANDIDATES.md 末尾的表只列编号、改动与配置。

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

TRACK = {
    "I0": "image",
    "I1": "image",
    "I2": "image",
    "I3": "image",
    "I4": "image",
    "T1": "text",
    "T2": "text",
    "T3": "text",
}
OUTPUT = {
    "I0": "sheet",
    "I1": "sheet",
    "I2": "sheet",
    "I3": "sheet",
    "I4": "uv",
    "T1": "json",
    "T2": "json",
    "T3": "json",
}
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
        "I0": (I0, STD_IMAGES),
        "I1": (I1, STD_IMAGES),
        "I2": (I2, STD_IMAGES),
        "I3": (I1, STD_IMAGES),
        "I4": (I4, ["ref", "template_uv", "example_uv", "mario_art"]),
        "T1": (T1, STD_IMAGES),
        "T2": (T2, STD_IMAGES),
        "T3": (T1, STD_IMAGES),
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

JSON_RULE_128 = JSON_RULE.replace(
    "[32 strings, each 16 characters]", "[64 strings, each 32 characters]"
).replace("[32 strings, each 8 characters]", "[64 strings, each 16 characters]")
RULES_2_8_128 = RULES_2_8.replace("The head is 8×8 cells", "The head is 16×16 cells").replace(
    "The face is only 8×8 cells", "The face is only 16×16 cells"
)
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
SCALE = {"I0P": 2, "I1P": 2, "T1P": 2, "F0P": 2}  # 这些提示词固定 128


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


# ---------------------------------------------------------------- 128 · 直接画展开图（2026-11-27 起）
# 示例换回社区 5 星、无缺面的马里奥皮肤 s029：Image 3 马里奥原画，Image 4 这张皮肤在游戏里的
# 正面与斜侧面，Image 5 这张皮肤的展开图（64 的皮肤画在 128 模板上，每个像素占 2×2 格）。
#   U0P：同学原版 + 最小改动；U1P：我写的规则版（针对接缝、侧面、外层重写）。
STD_IMAGES_UV128 = ["ref", "uv_template_128", "mario_art", "example_ingame", "example_uv_128"]

U0P = (
    FRIEND_ORIGINAL.replace(
        "（原画为\nImage 4，结果为 Image 3）",
        "（原画为\nImage 3，结果为 Image 5，Image 4 是它在游戏里的样子）",
    )
    + """
尺寸采用 128×128 高清皮肤，直接画成皮肤展开图：按 Image 2 的展开图模板来画，保持模板的布局和
格子，一格就是皮肤上的一个像素。Image 5 是 64×64 的皮肤，每个像素在图上占 2×2 格；你的分辨率
是它的两倍。"""
)

U1P = """You are designing a Minecraft Java Edition player skin for the character in Image 1,
as a 128×128 HD skin texture.

Image 2 is the blank skin texture (UV layout) drawn 16 times larger: every small
square is one pixel of the skin. Each body part is a box, and its six faces are the
labelled rectangles. Grey regions are the base layer; pale-blue regions marked "+"
are the outer layer (hat, jacket, sleeves, trousers), drawn slightly larger than the
body in the game.
Image 3 is Mario's artwork. Image 5 is Mario's finished skin in this layout (a 64×64
skin, so each of its pixels covers 2×2 squares of Image 2). Image 4 shows that skin
in the game, from the front and at an angle.

Fill in Image 2 for the character in Image 1, the way Image 5 was made from Image 3.

Rules
1. Keep the canvas, the region positions and the grid exactly as in Image 2. Paint
   only inside the regions and leave everything outside them white. No labels,
   text, extra figures, shadows or borders.
2. In every row of faces — RIGHT | FRONT | LEFT | BACK — neighbouring faces meet at a
   real corner of the box, and the right edge of BACK wraps round to the left edge
   of RIGHT. Colours and lines must run on across every shared edge. The character's
   own right side is the RIGHT face (on the viewer's left when seen from the front).
3. The sides of the head are the sides of a box, not a profile: carry the hair,
   helmet or hood round from the front and back. Draw eyes, nose and mouth only on
   HEAD FRONT. Arm and leg RIGHT/LEFT faces carry the sleeves and trousers round in
   the same way.
4. TOP faces show the part from above (hair or hat on the head, shoulders on the
   arms); BOTTOM faces show it from below (chin and neck, hands, shoe soles).
5. Leave outer-layer regions white unless the character needs something that stands
   off the body: hair volume, a hood, a collar, armour plates.
6. One flat colour per square — no gradient or blur inside a square. Use two or three
   shades of each material for shading; at most 40 colours in total.
7. People recognise a skin by its costume, signature colours and emblems: put them on
   the body, arms and legs. The face is only 16×16 squares: make the eyes dark and
   mirrored, with a light square between separate dark features.
8. Colours only need to roughly match Image 1; the style must stay clean pixel art
   like Image 5."""

TRACK.update({"U0P": "image", "U1P": "image"})
OUTPUT.update({"U0P": "uv", "U1P": "uv"})
SCALE.update({"U0P": 2, "U1P": 2})
_UV_TABLE = {"U0P": U0P, "U1P": U1P}
_build_k_old = build_k


def build_k(pid: str, rnd: int = 1, k: int = 1) -> tuple[str, list[str]]:  # noqa: F811
    if pid in _UV_TABLE and rnd == 1 and k == 2:
        return _UV_TABLE[pid], STD_IMAGES_UV128
    return _build_k_old(pid, rnd, k)


# ---------------------------------------------------------------- 接缝标注 A/B（2026-11-28）
# 两组只差"模板和示例上有没有接缝色条 + 朝向箭头"（以及提到色条的一句话）。
# 示例统一换成社区 5 星马里奥 s029（侧面是作者真画的），并附游戏内正面/斜侧面图。
STD_IMAGES_S1A = ["ref", "template_128", "example_128_plain", "mario_art", "example_ingame"]
STD_IMAGES_S1B = ["ref", "template_128_marked", "example_128_marked", "mario_art", "example_ingame"]

_HEAD_S1 = """You are designing a Minecraft Java Edition player skin for the character in
Image 1, at 128×128 — the high-resolution (HD) skin format, where every body part
has twice as many pixels in each direction as a standard 64×64 skin.

Image 2 is a blank 128×128 skin sheet. It shows a figure from four sides — FRONT,
RIGHT, BACK, LEFT — on a grid where one cell is one pixel of the final skin.
Image 3 is the same sheet filled in for Mario (a 64×64 skin, so each of its pixels
covers 2×2 cells). Image 4 is the Mario artwork it was made from, and Image 5 shows
that skin in the game, from the front and at an angle."""

_STRIPS = """
Coloured strips outside the grid mark the corners of the body: two edges with the
same colour are the same corner, so the pattern must run on across them. The arrows
above the side views point to the side where the face is."""

_RULE9 = """9. The figure is made of boxes, and each side view shows the side of a box, not a
   profile. Where FRONT meets RIGHT or LEFT, and where BACK meets them, colours and
   lines must continue round the corner. Hair, helmet or hood carries round the sides
   of the head; eyes, nose and mouth appear only on FRONT. In the RIGHT view the face
   side is on the right; in the LEFT view it is on the left."""

S1A = f"{_HEAD_S1}\n\n{FILL_128P}\n\nRules\n{RULE1_128P}\n{RULES_2_8_128P}\n{_RULE9}"
S1B = (
    f"{_HEAD_S1}\n{_STRIPS}\n\n{FILL_128P}\n\nRules\n{RULE1_128P}\n{RULES_2_8_128P}\n"
    + _RULE9.replace(
        "must continue round the corner.",
        "must continue round the corner — across\n   the same-colour strips.",
    )
)
S1B = S1B.replace(
    "No shadow, outline, border,\n   text or extra figures.",
    "No shadow, outline, border,\n   text or extra figures; you may keep or drop the coloured strips and arrows.",
)

TRACK.update({"S1A": "image", "S1B": "image"})
OUTPUT.update({"S1A": "sheet", "S1B": "sheet"})
SCALE.update({"S1A": 2, "S1B": 2})
_S1_TABLE = {"S1A": (S1A, STD_IMAGES_S1A), "S1B": (S1B, STD_IMAGES_S1B)}
_build_k_prev = build_k


def build_k(pid: str, rnd: int = 1, k: int = 1) -> tuple[str, list[str]]:  # noqa: F811
    if pid in _S1_TABLE and rnd == 1 and k == 2:
        return _S1_TABLE[pid]
    return _build_k_prev(pid, rnd, k)


# ---------------------------------------------------------------- "盒子表面"描述 S2（2026-11-28）
# S1 轮发现：模型把左右两列当成"角色转身的侧面像"来画（带眼睛/眼镜/鼻子）。
# 诱因：①开头说"从四个方向展示一个人物"（= 角色三视图的说法）；②模板写着"face points →"；
# ③"侧面不是侧面像"只在最后一条规则里提了一句。
# S2 只改描述：一开头就讲清"skin = 六个盒子表面的颜料，这张纸把各个面摊平"，
# 明说"不是三视图、不是从别的角度画"，单列一节说侧面上该画/不该画什么；
# 模板和示例的列名改为 RIGHT SIDE / LEFT SIDE、提示改为"joins FRONT"（格子位置与 S1A 完全相同）。
STD_IMAGES_S2 = ["ref", "template_128_box", "example_128_box", "mario_art", "example_ingame"]

S2 = """You are painting a Minecraft Java Edition player skin for the character in Image 1,
at 128×128 — the high-resolution (HD) skin format, where every body part has twice
as many pixels in each direction as a standard 64×64 skin.

What you are making
A Minecraft player is a toy built from boxes: one head, one body, two arms, two legs.
A skin is the paint on the surface of those boxes. Image 2 is a painting sheet that
lays those surfaces out flat on a grid, one cell = one pixel of the skin:
- FRONT: the front faces of all the boxes.
- BACK: the back faces of all the boxes.
- RIGHT SIDE and LEFT SIDE: the narrow side faces of the head, arm and leg boxes.
This is NOT a character turnaround or model sheet, and nothing on it is drawn from
another angle. The side columns are not the character turned sideways: they are the
paint on the side of each box, which you only see when the toy is turned in the game.

Image 3 is the same sheet painted for Mario (a 64×64 skin, so each of its pixels
covers 2×2 cells). Image 4 is the Mario artwork it was made from. Image 5 shows the
finished skin in the game, from the front and turned at an angle: on the turned head,
the side of the head box shows only cap, hair, ear and sideburn — the eyes, nose and
moustache are all on the front face.

Paint Image 2 for the character in Image 1, the way Image 3 was painted.

What goes on the side faces
- Head side: what you would see at the side of the character's head — hair, helmet
  or hood, an ear, a sideburn, the arm of a pair of glasses. Never eyes, a nose, a
  mouth or the outline of a face. Cut out a RIGHT SIDE or LEFT SIDE head square on its
  own: it must not look like a face.
- Arm and leg sides: the side of the sleeve, glove, trouser leg or boot.
- Each side square touches FRONT along one edge (marked "joins FRONT" on the sheet)
  and BACK along the other. Along those edges the colours must match the
  neighbouring FRONT or BACK cells, so the pattern runs on round the corner of the box.

Rules
1. Keep the sheet exactly as given: same canvas size, same four columns, same
   positions, same grid, plain white background. No shadow, outline, border,
   text or extra figures.
2. One flat colour per cell. No gradients, anti-aliasing, blur or dithering.
3. The grid fixes the proportions. The head is 16×16 cells and exactly as wide as
   the body. Do not enlarge the head.
4. The face (on FRONT only) is 16×16 cells. Make the eyes dark enough to read, mirror
   the two eyes, and leave at least one light cell between separate dark features
   (eyes, brows, mouth) so they do not merge into one shape.
5. People recognise a skin by its costume and colour blocking, not by facial
   detail. Put the character's most distinctive elements — signature colours,
   outfit structure, accessories, emblems — on the body, arms and legs.
6. At most 40 colours in total. Colours only need to roughly match Image 1;
   the style must stay clean pixel art like Image 3.
7. Anything that sticks out of the body in Image 1 (halo, wings, a wide cape,
   tail, big hair, a held object) must be painted inside the grid: a cape on BACK,
   a halo as a band round the top of the head, and so on."""

TRACK.update({"S2": "image"})
OUTPUT.update({"S2": "sheet"})
SCALE.update({"S2": 2})
_S1_TABLE["S2"] = (S2, STD_IMAGES_S2)


# ---------------------------------------------------------------- 压缩版 S3（2026-11-28）
# 依据检索到的指南：Seedream 提示词宜短（fal：约 200 词内）；每张参考图写明职责、给冲突优先级
# （BLOCK 论文的 A 管内容 / B 管结构 / C 管风格）；改图写明不变项（OpenAI"只改 X"）；
# 否定句只留一句压"三视图"先验。图片、模板、示例与 S2 完全相同，只差文字。
S3 = """Paint a Minecraft Java Edition player skin for the character in Image 1, at 128×128 (HD).

Image 2 is the painting sheet. Fill only its empty grid cells; keep every label, grid line
and position exactly as they are, on a white background. One cell = one skin pixel: one
flat colour per cell, no gradients or anti-aliasing, at most 40 colours.

The sheet is the surface of a blocky toy made of boxes (head, body, arms, legs), laid out
flat: the FRONT faces, the BACK faces, and the narrow RIGHT SIDE and LEFT SIDE faces of the
head, arms and legs. It is not a character turnaround: nothing is drawn turned sideways.

Side faces show what is at the side of each box: hair, helmet or hood, an ear, a sideburn,
the arm of a pair of glasses; the side of a sleeve, glove, trouser leg or boot. The face
(eyes, nose, mouth) exists only on FRONT. Where a side square meets FRONT (marked
"joins FRONT") or BACK, the colours match, so the pattern runs on round the corner.

Image 3 is this sheet painted for Mario (each Mario pixel covers 2×2 cells); paint the
same way. Image 4 is the Mario art it came from. Image 5 is that skin in the game, from
the front and turned: its head side shows only cap, hair and ear.

Image roles: Image 2 fixes the layout; Image 1 gives only the character's look; Image 3
shows how to paint; Images 4 and 5 are for understanding only. If they conflict: layout
first, then the side-face rules, then likeness, then style.

Keep the head 16×16 cells, exactly as wide as the body. Make the eyes dark, mirrored and
separated by light cells. Show the character mainly through costume colours and emblems
on the body, arms and legs. Paint anything that sticks out (cape, wings, a held object)
inside the grid, for example a cape on BACK."""

TRACK.update({"S3": "image"})
OUTPUT.update({"S3": "sheet"})
SCALE.update({"S3": 2})
_S1_TABLE["S3"] = (S3, STD_IMAGES_S2)


# ---------------------------------------------------------------- 固定机位渲染 R1（2026-11-28）
# 借 BLOCK（arXiv 2603.03964）的思路：模型不画摊平的四视图，而是给一个固定机位的 3D 人物
# 上色（左：前右斜侧；右：后左斜侧），再由 convert3d 按已知的机位把像素收回皮肤格子。
# Image 2 = 灰色模板渲染（淡网格 = 64 皮肤的像素大小），Image 3 = s029 马里奥按同机位渲染。
STD_IMAGES_R1 = ["ref", "template_render", "example_render", "mario_art"]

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

TRACK.update({"R1": "image"})
OUTPUT.update({"R1": "render"})
SCALE.update({"R1": 2})
_S1_TABLE["R1"] = (R1, STD_IMAGES_R1)


# ---------------------------------------------------------------- slim 体型 R1S（2026-11-28）
# 与 R1 同一流程，只换成 slim（Alex，手臂 3 像素宽）体型的模板和示例。示例换成开源 3D 皮肤预览库
# skinview3d（MIT）里的一张 slim 初音未来皮肤，Image 4 是初音官方插画（Piapro Character License，
# 允许非商业使用）。提示词只改三处：说明模板是 slim 体型、示例不再是马里奥、示例同样是细手臂。
STD_IMAGES_R1S = ["ref", "template_render_slim", "example_render_slim", "example_art_slim"]
R1S = R1.replace(
    "Image 2 is a fixed 3D render of the Minecraft player model,",
    "Image 2 is a fixed 3D render of the slim Minecraft player model (thin arms, 3 pixels wide),",
).replace(
    "Image 3 is an example: Mario's skin rendered in exactly this way, made from the art in\n"
    "Image 4.",
    "Image 3 is an example: a character's skin rendered in exactly this way, also with thin\n"
    "arms, made from the art in Image 4.",
)
assert R1S != R1 and "Mario" not in R1S

SKIN_MODEL: dict[str, str] = {"R1S": "slim"}
TRACK.update({"R1S": "image"})
OUTPUT.update({"R1S": "render"})
SCALE.update({"R1S": 2})
_S1_TABLE["R1S"] = (R1S, STD_IMAGES_R1S)
