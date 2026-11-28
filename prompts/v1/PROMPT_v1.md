# 跨模型实验 · 提示词 v1（草案，待定稿后冻结）

目标分辨率：**64×64 Java 原版**。随提示词一起发送的图片：

| 序号 | 图片 | 作用 |
|---|---|---|
| Image 1 | 目标角色参考图 | 要做成皮肤的角色 |
| Image 2 | `template_64.png` | 空白四视图模板：1 格 = 皮肤上 1 像素 |
| Image 3 | `example_mario_64.png` | 已填好的示例（社区 5 星马里奥皮肤 s029） |
| Image 4（可选） | 马里奥原画 | 让模型看到"原画 → 皮肤"的对应关系 |

---

## A · 图像模型版（在模板上直接画）

```
You are designing a Minecraft Java Edition player skin (64×64 texture) for the
character in Image 1.

Image 2 is a blank skin sheet. It shows a figure from four sides — FRONT, RIGHT,
BACK, LEFT — on a grid where one cell is one pixel of the final skin.
Image 3 is the same sheet filled in for Mario. [Image 4 is the Mario artwork
that Image 3 was made from.]

Fill in Image 2 for the character in Image 1, the way Image 3 was filled in.

Rules
1. Keep the sheet exactly as given: same canvas size, same four views, same
   positions, same grid, plain white background. No shadow, outline, border,
   text or extra figures.
2. One flat colour per cell. No gradients, anti-aliasing, blur or dithering.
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
   two views meet.
```

## B · 文本模型版（不画图，直接写像素）

前两段与 A 相同，规则 2–8 相同，规则 1 与输出格式替换为：

```
Do not draw an image. Output only JSON in this form:

{
  "palette": {"a": "#RRGGBB", "b": "#RRGGBB", ...},   // at most 24 keys
  "front": [32 strings, each 16 characters],
  "right": [32 strings, each 8 characters],
  "back":  [32 strings, each 16 characters],
  "left":  [32 strings, each 8 characters]
}

Each character is one cell, top row first. Use "." for cells outside the
figure (for example beside the head in the FRONT view). Rows and widths must
match the grid in Image 2 exactly.
```

---

## 设计说明（为什么这么写）

- **不说"降采样"。** 要的是按目标分辨率重画，不是缩小。上一轮 GPT 自己理解对了，但不能指望每个模型都理解对。
- **规则 3 防大头。** 上一轮 GPT 画的头是 20×21 格，标准是 16×16。
- **规则 4 来自三次同类失误**：九月刘海盖住眼睛、image2 的平移眼、八字胡粘成"H"。
- **规则 5 是 n=48 研究的结论，直接写进提示词。**
- **规则 7 来自派蒙**：光环浮不起来，披风正面看不见。
- **两个版本共用同一套规则**，区别只在输出形式。这样比较的是"画图"和"写像素"两种做法，不会混进提示词的差异。
- **马里奥是示例，所以测试集里不能有马里奥**，否则相当于把答案给了模型。
