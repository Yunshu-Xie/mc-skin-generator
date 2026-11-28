# 提示词备选 · 先在开发集上筛选，再冻结

2026-11-18 · 草案

## 为什么不现在冻结，也不边比模型边改

- 提示词的影响可能比模型更大：朋友那段大白话的设计效果胜过手写规则。不能拍脑袋定一个。
- 但在测试角色上反复改提示词，会把结果改得好看却不可信（n=9 的教训）。
- 所以：**开发集上比提示词 → 选出来冻结 → 测试集上比模型。** 开发集角色永不进入测试集。

## 设计：以 I1 为中心的消融

每个备选只比 I1 多改一处，比出来的差别才能归因到那一处。

| 编号 | 名称 | 相对 I1 改了什么 | 检验的问题 | 依据 |
|---|---|---|---|---|
| **I0** | 朋友原版 | 去掉规则，只留风格要求 | 规则是帮忙还是束手束脚？ | 朋友的提示词设计效果好、格式不对 |
| **I1** | 规则版 | —（中心） | — | 项目的测量与失误记录 |
| **I2** | 先规划后画 | 加"先列三个最显著特征和配色，再画" | 显式挑选特征能否提升辨识度？ | 梯子实验 k\*=1–2；"图片 → 语义 → 图片" |
| **I3** | 画完对照修改 | 加一轮：看渲染结果对照原图，改三处 | 对照修改值不值多花的一倍成本？ | 派蒙 v1→v2 |
| **I4** | 直接画展开图 | 输出格式换成 UV 展开图 | 四视图这一层是否必要？ | 朋友的 GPT 最后在做展开图 |
| **T1** | JSON 规则版 | 文本模型，输出像素 JSON | "写像素"对"画图" | 手画派蒙 |
| **T2** | JSON + 先规划 | T1 加规划 | 规划对文本模型是否同样有效？ | 同 I2 |
| **T3** | JSON + 对照修改 | T1 加修改一轮 | 对照修改对文本模型是否同样有效？ | 同 I3 |

## 输入图片

| | 图 | 用于 |
|---|---|---|
| Image 1 | 目标角色参考图 | 全部 |
| Image 2 | 四视图空白模板 `template_64.png` | I0–I3、T1–T3 |
| Image 2′ | 展开图模板 `template_uv_64.png` | I4 |
| Image 3 | 马里奥四视图示例 / 展开图示例 | 对应版本 |
| Image 4 | 马里奥原画 | I0 必需（朋友的写法依赖"原画→皮肤"示例对），其余可选 |
| Image 5 | 第一轮结果的渲染图（正面+背面） | 仅 I3、T3 的第二轮 |

---

## 实现说明（2026-11-19）

`tools/xmodel/prompts.py` 是执行用的正本。图像模型只能出图、不能先写字，所以两处措辞按此调整（文本轨照原样）：
- I2："write a short plan" → "work out a short plan (do not write it in the image)"。
- I3 第二轮：Image 2 换成模型自己的第一轮输出，Image 5 是"第一轮转换出的皮肤画回四视图"（即真正进游戏的样子）；"List the three differences" → "Find … (do not write them in the image)"。
- I4 增加一句 "Image 4 is the Mario artwork"，与其他版本输入一致。

## 提示词全文

### I0 · 朋友原版（只改输出格式）

```
我现在希望自己给 minecraft 制作一款皮肤，我会给你一张高清图片（Image 1），
请你将其降采样成一个马赛克图片，但这个降采样不是简单的直接降采样，降采样后
的马赛克图需要保留原有的风格，让人一眼就看出来是原始的形象，同时也不限制每
一个地方的颜色都和之前完全一致，只需要大致对应即可，无需追求色彩的严格一致，
但是要保证风格的严格一致。我同时给你了一个马里奥及其降采样后的示例（原画为
Image 4，结果为 Image 3），请你参照这个示例，将我的高清图片降采样。
尺寸采用 Java 版 64×64，画在 Image 2 的四视图模板上，保持模板的布局和格子。
```

### I1 · 规则版（中心）

```
You are designing a Minecraft Java Edition player skin (64×64 texture) for the
character in Image 1.

Image 2 is a blank skin sheet. It shows a figure from four sides — FRONT, RIGHT,
BACK, LEFT — on a grid where one cell is one pixel of the final skin.
Image 3 is the same sheet filled in for Mario. Image 4 is the Mario artwork
that Image 3 was made from.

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

### I2 · 先规划后画 = I1 前插入：

```
Before drawing, write a short plan:
1. Rank the three visual elements that make this character recognisable from a
   distance, where the whole figure is only a few dozen pixels tall. Prefer
   costume, signature colours and accessories over facial detail.
2. Choose a palette of at most 24 colours and say what each one is for.
3. For each of the four views, say where each of the three elements goes.
Then fill in Image 2 following your plan and the rules below.
```

### I3 · 画完对照修改 = I1 一轮后，第二轮发送：

```
Image 1 is the character. Image 5 is the skin you made, rendered as it looks in
the game from the front and the back.

List the three differences that most reduce how recognisable Image 5 is as the
character in Image 1. Look at costume, signature colours and accessories before
facial detail. Then output a corrected sheet that fixes them, following all the
rules from before.
```

### I4 · 直接画展开图

```
You are designing a Minecraft Java Edition player skin for the character in
Image 1. Output the skin texture itself, in the standard 64×64 Minecraft skin
layout.

Image 2 shows the layout drawn 16 times larger so the regions are readable:
each 16×16 block is one pixel of the skin. Grey regions are the base layer.
Blue regions marked "+" are the outer layer (hat, jacket, sleeves, trousers):
leave them white unless the character needs a second layer there.
Image 3 is Mario's skin in this layout.

Output a 1024×1024 image at the same scale as Image 2 — every skin pixel a flat
16×16 block — on white, with no labels and no grid lines.
```
其后接 I1 的规则 2–8。

### T1 · JSON 规则版

I1 的前两段与规则 2–8，规则 1 换成：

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

### T2 · = T1 前插入 I2 的规划段（把 "fill in Image 2" 改成 "write the JSON"）

### T3 · = T1 一轮后，第二轮发送 I3 的修改段（把 "output a corrected sheet" 改成 "output the corrected JSON"）

---

## 开发集（4 个角色，永不进入测试集）

| 角色 | 为什么选它 |
|---|---|
| 钢铁侠 | 盔甲 + 面罩，测"脸即服装" |
| 灶门炭治郎 | 市松格羽织，测**花纹**能否在 64×64 下保住 |
| 初音未来 | 双马尾远超头部轮廓，测规则 7 |
| 哈利·波特 | 长袍 + 眼镜 + 伤疤，测面部小特征与深色粘连 |

## 筛选轮规模与成本估计

| 轨道 | 备选 | 模型 | 角色 | 调用次数 | 估计成本 |
|---|---|---|---|---|---|
| 图像 | I0–I4（5 个） | 2 个（OpenAI 1 + Google 1） | 4 | 40 + I3 第二轮 8 = 48 | $3–6 |
| 文本 | T1–T3（3 个） | 1 个 | 4 | 12 + T3 第二轮 4 = 16 | $1–4 |

评分：52 张（I3/T3 只评修改后的版本），同一轮盲评，约 12 分钟。

## 选择规则（预注册，看结果前定死）

1. 主指标：每个备选在 4 个角色、各模型上的**平均星级**。
2. **默认保留 I1 / T1。** 只有平均星级**高出至少 0.5 星**、且转换器解析成功率不低于 75% 的备选才能取代它。单张样本噪声大，小差距不当真。
3. I3 / T3 另报"每多一颗星多花多少钱"，由你决定值不值。
4. 若两个图像模型的最优提示词不同（提示词与模型有交互），把前两名都带进模型比较，作为一个因素。
5. 选定后冻结，写入预注册，再进入测试集上的跨模型比较。

---

## 之后加入的提示词（全文只在 `tools/xmodel/prompts.py`）

v1 筛选之后的提示词改动频繁，全文不再复制到这里，以 `prompts.py` 为唯一正本。
每行对应一轮实验；路线演变与失败原因见 `docs/ROUTES.md`。

| 编号 | 日期 | 输出 | 相对上一版改了什么 | 配置 |
|---|---|---|---|---|
| I0P / I1P / T1P / F0P | 11-25 | 四视图 / JSON（128） | 示例换成同学 GPT 画的 128 派蒙皮肤；色数上限放宽到 40 | I0P/I1P：`xmodel_128.json`、`xmodel_seedream.json`；T1P/F0P：`tools/xmodel/selftest.py` |
| U0P / U1P | 11-27 | 展开图（128） | 直接画 UV 展开图：U0P = 同学原版 + 最小改动，U1P = 针对接缝、侧面、外层重写的规则版；示例换回马里奥 s029 | `xmodel_uv.json` |
| S1A / S1B | 11-28 | 四视图（128） | 回到四视图；B 组在模板和示例上加同色接缝条与朝向箭头，A 组为对照 | `xmodel_seam.json` |
| S2 | 11-28 | 四视图（128） | 改描述：皮肤 = 盒子表面的颜料，"不是角色三视图"；列名改为 RIGHT SIDE / LEFT SIDE | `xmodel_s2.json`、`xmodel_s23.json` |
| S3 | 11-28 | 四视图（128） | S2 压缩到约 325 词，加图片职责与冲突优先级、明确不变项 | `xmodel_s23.json` |
| **R1** | 11-28 | **3D 渲染（128）** | 改表示法：给固定机位的灰色 3D 人物上色，`convert3d.py` 回投成皮肤（当前主线） | `xmodel_render.json`、`xmodel_render2.json` |
