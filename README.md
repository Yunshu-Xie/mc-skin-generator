# mc-skin-generator

角色图 → Minecraft 皮肤（默认 **128×128**，同时导出一份 64×64；classic 与 slim 两种体型）。

**生图模型负责"画"，算法负责"几何"。** 模型只需要给一个固定机位的灰色 3D 人物上色，
渲染图上每个像素属于皮肤的哪个格子是事先算好的，程序据此把颜色回投成一张可以直接用的皮肤。

![示例：加藤惠](docs/img/demo.png)

*示例角色：加藤惠（《路人女主的养成方法》），参考图是一张跳跃姿势、带花和杂物的插画。
同一提示词跑两次，两次都放在这里，没有挑选。③ 是可以直接放进游戏的皮肤文件（128×128，只有底层），
④ 是把这张皮肤从模型没画过的角度重新渲染，用来检查它在游戏里转一圈是否还成立。*

## 怎么做到的

> 这个方法借鉴自 BLOCK 论文（[arXiv:2603.03964](https://arxiv.org/abs/2603.03964)）：先让模型画出固定机位的人物预览，
> 再把预览转换成皮肤。本项目把第二步换成了不需要训练的几何回投，见文末[致谢](#致谢)。

![流程](docs/img/pipeline.png)

1. **模板**：`tools/xmodel/render3d.py` 按玩家模型的真实尺寸（头 8×8×8，身体 8×12×4，四肢 4×12×4）
   正交渲染一个灰色人物，左格从右前方看，右格从左后方看。渲染时同时记下每个像素对应的皮肤格子（ID 图）。
2. **上色**：生图模型收到角色图、灰色模板和一个画好的示例，在**不改形状和机位**的前提下给盒子表面上色
   （提示词 R1，全文在 `tools/xmodel/prompts.py`）。
3. **回投**：`tools/xmodel/convert3d.py` 先把输出的人物剪影对齐模板，再按 ID 图只取每个格子中心的像素、
   去掉模板自带的明暗，得到皮肤。两格都看不到的面（四肢内侧、身体侧面、底面，约 32%）用相邻可见面的边缘色补。

为什么不直接让模型画摊平的皮肤或四视图：模型会把侧面格画成侧脸（"角色三视图"的先验），
正面和侧面的交界永远对不上。换成 3D 渲染之后，这正是模型见得最多的画面，接缝问题随之消失。
完整的路线演变、每条路为什么不行，见 **[docs/ROUTES.md](docs/ROUTES.md)**。

## 现在的效果与局限

- **转换可靠**：已知皮肤"渲染 → 转回"，可见格子 100% 还原；输出被缩放、平移、改尺寸后错格 ≤ 0.6%。
- **实测**（Seedream 5.5，每个条件跑 2～3 次，不重跑、不挑选）：11 个角色共 27 次调用，出图 17 张，
  **17 张全部转换成功**，人物剪影与模板的重合度（IoU）0.935～0.996。成功的角色：钢铁侠、哈利·波特、
  皮卡丘、Inkling、Joker、加藤惠（classic 与 slim 体型都试过）。
- **内容审核是最大的限制**：其余 10 次调用被模型拒绝（Link、Cloud、派蒙、炭治郎、初音，各 2 次）。
- **细节不稳定**：同一提示词多跑几次，配饰可能时有时无（例如加藤惠的贝雷帽）。在配置的 `character_notes`
  里写一句必须保留的特征可以解决，加上"白色贝雷帽"之后 3 次全部画出。
- 外层（第二层的凸起效果）还没有做；约 32% 看不见的面（四肢内侧、身体侧面、底面）是用边缘色补出来的。

## 快速开始（生图路线）

```bash
git clone https://github.com/Yunshu-Xie/mc-skin-generator.git
cd mc-skin-generator
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env          # 填入 OPENROUTER_API_KEY
```

把角色图放进 `skins/_runs/xmodel/inputs/refs/<名字>.png`，在配置文件（例如
`prompts/v1/xmodel_render.json`）的 `characters` 里加上 `"<名字>": "角色全名"`，然后：

```bash
python3 -m tools.xmodel.run plan --config prompts/v1/xmodel_render.json        # 只估价，不调用
python3 -m tools.xmodel.run run  --config prompts/v1/xmodel_render.json --yes  # 调用并转换
```

结果写在 `skins/_runs/xmodel/<phase>/`：`*.png` 是模型原图，`*_skin.png` 是皮肤，
`*_skin64.png` 是同一张图转出的 64×64 版，`*_sheet.png` 是同机位重新渲染的预览，`gallery.html` 是总览页。

**分辨率。** 默认主皮肤是 128×128（Bedrock 原生，Java 需要 HD Skins / CustomSkinLoader 之类的模组），
另附一份 64×64（原版 Java 只认这个尺寸）。两者来自同一张模型输出，只是取色的格子大小不同，不额外花钱。
64×64 的脸只有 8×8 像素，眼镜、细条纹这类细节会丢一些。想只出 64×64，把配置里的 `skin_scale` 改成 `1`，
或者临时加参数：

```bash
python3 -m tools.xmodel.run run --config prompts/v1/xmodel_render.json --yes --skin-scale 1
python3 -m tools.xmodel.run reconvert --config prompts/v1/xmodel_render.json --skin-scale 1   # 已有结果重新转换，不花钱
```

**体型。** 提示词 `R1` 是 classic（手臂 4 像素宽），`R1S` 是 slim（手臂 3 像素宽，配 slim 模板和示例），
例子见 `prompts/v1/xmodel_slim.json`。原版游戏里换皮肤时要选对应的体型，否则手臂会错位。

**角色要点。** 想让某个特征一定出现，在配置里加：

```json
"character_notes": {"<名字>": "She wears a soft white beret on top of her head."}
```

程序会把这句拼在提示词末尾（例子见 `prompts/v1/xmodel_slim_beret.json`）。

**费用（单次生成）。**

| 项目 | 数值 |
|---|---|
| 一个角色 = 一次调用 | Seedream 5.5（OpenRouter，2K 输出）**$0.067 / 次**，实测 12 次全部是这个价，约 25 秒出图 |
| 128 与 64 两个版本 | 同一次调用转出，不另收费 |
| 被内容审核拒绝 | 不收费，记为"拒绝"，程序不会自动重试 |
| `plan` 的估价 | 按配置里的 `est_usd`（$0.08 / 次）算，比实际略高 |
| 每轮上限 | 配置里的 `budget_usd`（默认 $15）；估价超过剩余预算时，跑到预算用完为止 |

例如 10 个角色、每个跑 2 次，约 $1.3。离线检查整条流程可以加 `--mock`：不联网、不花钱。

**示例要自备。** 提示词除了角色图和灰色模板（已在仓库里），还要一个"示例对"：一张画好的皮肤按同一机位的渲染图
（Image 3），以及这张皮肤所依据的原画（Image 4）。实验里用的是一张社区马里奥皮肤和马里奥官方图，
版权原因不进仓库。换成你有权使用的皮肤和原画即可：

```bash
python3 -m tools.xmodel.render3d example 你的皮肤.png skins/_runs/xmodel/example_mario_render.png
cp 对应的原画.png skins/_runs/xmodel/inputs/mario_art.png
```

（文件名沿用配置里的键名；也可以在配置的 `inputs` 里改路径。slim 体型的示例加 `--slim`：
`python3 -m tools.xmodel.render3d example --slim 你的slim皮肤.png 输出.png`。）

## 实验与研究记录

这个项目同时是一份研究记录，判据都写在运行之前。

| 文档 | 内容 |
|---|---|
| [docs/ROUTES.md](docs/ROUTES.md) | 五条路线的演变、失败原因与参考来源 |
| [docs/STUDY_N48.md](docs/STUDY_N48.md) | n=48：12 个像素指标与人评还原度全部无关；社区票数是有效代理 |
| [docs/STUDY_SPECTRAL.md](docs/STUDY_SPECTRAL.md) | 预注册的频域指标检验：预测成立（同样无关） |
| [docs/STUDY_M6_DRIFT.md](docs/STUDY_M6_DRIFT.md) | 评分者跨会话漂移，此后只做同一轮内的盲评比较 |
| [tools/xmodel/prompts.py](tools/xmodel/prompts.py) | 现行提示词 R1 / R1S 全文；各轮实验配置在 `prompts/v1/` |
| [docs/PLAN.md](docs/PLAN.md) | 项目计划与修订记录 |

## 历史版本

更早的两条路线已从主分支删除，完整代码保存在标签
[`archive/pre-cleanup-2026-11-28`](https://github.com/Yunshu-Xie/mc-skin-generator/tree/archive/pre-cleanup-2026-11-28)：

- **照片 → 皮肤的图像处理管线**（`app/`，FastAPI 网页版）：AI 只判断语义，像素由线性光 / OKLab 降采样和
  调色板量化从照片推导。工程上能用，但 8×8 / 16×16 的脸太小，"从照片保住本人的脸"最终判定失败。
- **让生图模型直接画摊平的四视图 / 展开图**（提示词 I0–I4、T1–T3、U0P/U1P、S1A/S1B、S2、S3）：
  侧面总被画成侧脸，接缝对不上。

两者为什么不行、怎么一步步走到现在的做法，见 [docs/ROUTES.md](docs/ROUTES.md)。

## 测试

```bash
pytest           # 3D 渲染↔皮肤往返（classic / slim、64 / 128）、补面、离线演练整条流程
ruff check .
```

## 致谢

生图路线的核心思路来自 **BLOCK**：*An Open-Source Bi-Stage MLLM Character-to-Skin Pipeline for Minecraft*
（[arXiv:2603.03964](https://arxiv.org/abs/2603.03964)）。它先让多模态模型按固定机位画出人物预览，
再把预览转换成皮肤贴图。感谢作者公开论文和全部提示词模板，本项目的模板设计和提示词里
"每张图各管什么、冲突时听谁的"的写法都受其启发。

两者的区别在第二步：BLOCK 用微调过的 FLUX.2 模型把预览图转成贴图；本项目在已知机位下直接算出
每个像素对应哪个皮肤格子，用确定性的几何回投完成转换，不需要训练。本项目没有使用 BLOCK 的代码或模型权重。

其余参考来源（论文、提示词指南、同类开源项目等）见 [docs/ROUTES.md](docs/ROUTES.md) 的参考一节。

## 版权说明

测试用的角色参考图、社区皮肤，以及用它们生成的皮肤，版权归原权利人，只作实验输入，**不进仓库**
（`skins/` 整个被 gitignore）。仓库里的数据只有编号、来源和测量数字。
slim 示例皮肤来自 [skinview3d](https://github.com/bs-community/skinview3d)（MIT）的示例文件，
示例原画是初音未来官方插画（Piapro Character License，允许非商业使用），同样不进仓库。

README 示例图中的加藤惠及其参考插画版权归原权利人（原作丸户史明，角色设计深崎暮人），
这里仅用于展示本项目的技术效果，不用于任何商业用途。
