# mc-skin-generator

角色图 → Minecraft 皮肤（默认 **128×128**，同时导出一份 64×64；也可以只出 64×64）。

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
- **实测**（Seedream 5.5，每个角色跑 2 次，不重跑、不挑选）：11 个角色共 22 次调用，出图 12 张，
  **12 张全部转换成功**，人物剪影与模板的重合度（IoU）0.935～0.996。成功的角色：钢铁侠、哈利·波特、
  皮卡丘、Inkling、Joker、加藤惠。
- **内容审核是最大的限制**：其余 10 次调用被模型拒绝（Link、Cloud、派蒙、炭治郎、初音，各 2 次）。
- 外层（第二层的凸起效果）还没有做；约 32% 看不见的面（四肢内侧、身体侧面、底面）是用边缘色补出来的。
- 只支持 classic（手臂 4 像素宽）的体型，还没有 slim（手臂 3 像素宽）。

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

**费用（单次生成）。**

| 项目 | 数值 |
|---|---|
| 一个角色 = 一次调用 | Seedream 5.5（OpenRouter，2K 输出）**$0.067 / 次**，实测 12 次全部是这个价，约 25 秒出图 |
| 128 与 64 两个版本 | 同一次调用转出，不另收费 |
| 被内容审核拒绝 | 不收费，记为"拒绝"，程序不会自动重试 |
| `plan` 的估价 | 按配置里的 `est_usd`（$0.08 / 次）算，比实际略高 |
| 每轮上限 | 配置里的 `budget_usd`（默认 $15）；估价超过剩余预算时，跑到预算用完为止 |

例如 10 个角色、每个跑 2 次，约 $1.3。

**示例要自备。** 提示词除了角色图和灰色模板（已在仓库里），还要一个"示例对"：一张画好的皮肤按同一机位的渲染图
（Image 3），以及这张皮肤所依据的原画（Image 4）。实验里用的是一张社区马里奥皮肤和马里奥官方图，
版权原因不进仓库。换成你有权使用的皮肤和原画即可：

```bash
python3 -m tools.xmodel.render3d example 你的皮肤.png skins/_runs/xmodel/example_mario_render.png
cp 对应的原画.png skins/_runs/xmodel/inputs/mario_art.png
```

（文件名沿用配置里的键名；也可以在配置的 `inputs` 里改路径。）

## 实验与研究记录

这个项目同时是一份研究记录，判据都写在运行之前。

| 文档 | 内容 |
|---|---|
| [docs/ROUTES.md](docs/ROUTES.md) | 五条路线的演变、失败原因与参考来源 |
| [docs/STUDY_N48.md](docs/STUDY_N48.md) | n=48：12 个像素指标与人评还原度全部无关；社区票数是有效代理 |
| [docs/STUDY_SPECTRAL.md](docs/STUDY_SPECTRAL.md) | 预注册的频域指标检验：预测成立（同样无关） |
| [docs/STUDY_M6_DRIFT.md](docs/STUDY_M6_DRIFT.md) | 评分者跨会话漂移，此后只做同一轮内的盲评比较 |
| [prompts/v1/CANDIDATES.md](prompts/v1/CANDIDATES.md) | 提示词各版本与对应的实验配置 |
| [docs/PLAN.md](docs/PLAN.md) | 项目计划与修订记录 |

## 早期方案：照片管线（`app/`）

上传一张照片，得到 128×128 皮肤（外加 64×64 兜底），附浏览器内 3D 预览。
这里 **AI 只判断语义**（脸、眼睛、上身、四肢在照片里的位置，以及各材质的颜色，约 20 个数字），
**像素全部由图像处理管线从照片本身推导**：线性光、OKLab、按内容选的降采样（脸用 DPID，衣服用众数色）、
全局联合调色板量化。设计原因见 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**。

![各降采样方法对比](docs/method-comparison.png)

这条线工程上能用，但 8×8 / 16×16 的脸太小，照片里的五官平均后就消失了，
"从照片保住本人的脸"这个目标最终判定失败，项目因此转向生图模型路线（见 docs/ROUTES.md ②③）。

```bash
cp .env.example .env      # 填入 GEMINI_API_KEY（留空也能跑，走默认版式）
uvicorn app.main:app --reload    # 打开 http://127.0.0.1:8000
```

| 方法 | 路径 | 说明 |
|---|---|---|
| `POST` | `/api/generate` | multipart 上传 + `model`（classic/slim）+ 可选 `ai_model`。返回 `skin_id` / `palette` / `roles` / `metrics` |
| `POST` | `/api/skin/{id}/recolor` | `{"old_color": "#3B5998", "new_color": "#B03030"}`。不调 AI |
| `GET` | `/api/skin/{id}.png` | 下载主贴图；`?vanilla=1` 取 64×64 兜底 |

调参工具：`python3 tools/compare.py --demo --eyes 0.385,0.210,0.615,0.250`（不花 API 额度）。

## 测试

```bash
pytest           # 142 项：色彩科学数值回归、照片管线、四视图/展开图转换、3D 渲染↔皮肤往返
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

README 示例图中的加藤惠及其参考插画版权归原权利人（原作丸户史明，角色设计深崎暮人），
这里仅用于展示本项目的技术效果，不用于任何商业用途。
