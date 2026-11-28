# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

角色图 / 照片 → Minecraft 皮肤。仓库里有两条路线：

1. **生图模型路线（当前主线，`tools/xmodel/`）**：生图模型给一个固定机位的灰色 3D 人物上色
   （`render3d.py` 渲染模板），`convert3d.py` 按已知机位把像素回投到皮肤格子。
   实验由 `tools/xmodel/run.py` 驱动，配置在 `prompts/v1/xmodel_*.json`，提示词全文在
   `tools/xmodel/prompts.py`。路线演变和失败原因见 `docs/ROUTES.md`。
2. **照片管线（早期方案，`app/`）**：AI **只**判断语义（各部位在照片里的 bbox + 角色颜色），
   像素由一条真实的图像处理管线从照片本身推导，默认输出 128×128（另附 64×64 兜底）+ 3D 预览 + 下载。
   FastAPI 后端，原生 HTML/JS 前端。**读 `app/` 的代码前先读 `docs/ARCHITECTURE.md`。**

照片管线的一句话版：旧管线让模型逐像素画 8×8 的脸，而语言模型没有像素级空间精度；
改成模型只回答"东西在哪、是什么颜色"，像素由 `app/imaging` 计算。

## Common Commands

```bash
# 安装依赖
pip install -e ".[dev]"          # 或：pip install fastapi uvicorn openai Pillow numpy python-multipart pydantic-settings pytest httpx ruff

# 开发服务器
uvicorn app.main:app --reload

# 测试
pytest
pytest tests/test_renderer.py -v
pytest tests/test_downscale.py::test_dpid_keeps_an_outlier_that_box_averages_away -v

# 渲染质量对比（不花 API 额度）
python3 tools/compare.py --demo --eyes 0.385,0.210,0.615,0.250
python3 tools/compare.py photo.jpg --face 0.38,0.05,0.66,0.27 --eyes 0.43,0.16,0.65,0.19
python3 tools/compare.py photo.jpg --ai     # 走真实 vision 调用

# 生图模型路线（需要 .env 里的 OPENROUTER_API_KEY）
python3 -m tools.xmodel.run plan --config prompts/v1/xmodel_render.json   # 只估价，不调用
python3 -m tools.xmodel.run run  --config prompts/v1/xmodel_render.json --yes
python3 -m tools.xmodel.run reconvert --config prompts/v1/xmodel_render.json --skin-scale 1  # 改出 64×64
pytest tests/test_xmodel_render3d.py -v                                  # 渲染↔皮肤往返测试

# Lint
ruff check . && ruff format .
```

## Configuration

`.env`：

- `OPENROUTER_API_KEY` — 生图模型路线（`tools/xmodel`）调用 OpenRouter 用；照片管线不需要
- `GEMINI_API_KEY` — Google AI Studio 的 API Key（https://aistudio.google.com/apikey）。**留空则整条管线走离线默认版式**，仍然可以跑通，方便本地开发和测试
- `GEMINI_BASE_URL` — Gemini 的 OpenAI 兼容端点
- `GEMINI_MODEL_FLASH` / `GEMINI_MODEL_FLASH_LITE` / `GEMINI_DEFAULT_MODEL` — 逐请求用 `ai_model` 字段（`"flash"` / `"flash-lite"`）选择
- `MAX_IMAGE_DIMENSION` — 发给 vision 前压缩到的最长边（默认 768）
- `SKIN_SCALE` — 1 = 64×64，2 = 128×128（默认）
- 渲染参数：`PALETTE_SIZE`（16）、`FACE_METHOD`（`dpid`）、`MATERIAL_METHOD`（`dominant`）、`PRESHARPEN`（0.45）、`DPID_LAMBDA`（1.4）

`app/config.py` 通过 pydantic-settings 读取。

## Architecture

### `tools/xmodel/` —— 生图模型路线（当前主线）
- **`render3d.py`** — 玩家模型（头 8³、身体 8×12×4、四肢 4×12×4，单位 = 64 皮肤的 1 像素）的正交渲染器。
  双格：前右斜侧 + 后左斜侧，默认 yaw 30° / pitch 20°。同时输出每个像素对应的皮肤格子（ID 图）
- **`convert3d.py`** — 生成图剪影对齐模板（缩放 + 平移，IoU 最大）→ 按 ID 图只取格子中心像素的中位数、
  除掉模板的固定明暗 → 看不见的面（四肢内侧、身体侧面、底面，约 32%）用相邻可见面的边缘色补
- **`prompts.py`** — 全部提示词与每个提示词附带的图片键名；`OUTPUT` 决定输出走哪个转换器
  （`sheet` 四视图 / `uv` 展开图 / `json` 像素 JSON / `render` 3D 回投）
- **`convert.py`** — 四视图、展开图、JSON 的转换器与 `seam_score`；`convert()` 按类型分派
- **`layout.py`** — 四视图 / 展开图模板与示例图的生成
- **`run.py`** — 实验驱动：估价（`plan`）、并行调用、预算上限、拒绝记录（内容审核拒绝记为 `refused`，不重跑）、画廊
- 3D 渲染路线的皮肤分辨率由配置 `skin_scale`（默认 2 = 128，另存 `*_skin64.png`）或 `--skin-scale` 决定；
  四视图 / 展开图 / JSON 的分辨率由提示词决定，不受它影响
- 只有 classic 体型（手臂 4 像素宽），slim 还没做
- 实验输出写到 `skins/_runs/xmodel/<phase>/`（被 gitignore；参考图版权归原权利人，不进仓库）

### `app/imaging/` —— 纯图像科学
无 AI、无 Web、无 Minecraft，进出都是 numpy 数组，全部可数值测试。

- **`color.py`** — sRGB ↔ **线性光** ↔ **OKLab**，ΔE，hex 边界转换。这一层之后没有任何代码在 sRGB 数值上做平均——在编码值上求平均没有数学意义，这是最经典的降采样 bug
- **`downscale.py`** — `box`（精确面积平均）、`dpid`（离本格均值越远权重越大，OKLab 距离）、`dominant`（众数色）；`unsharp` 预锐化补偿 16× 缩小的 MTF 损失；`fit_crop` 裁剪而非拉伸
- **`quantize.py`** — OKLab 里的加权 k-means（k-means++ 初始化，支持固定中心）；`Palette` 的前若干槽是**锚定的语义角色**，永不被优化器移动
- **`albedo.py`** — Retinex 近似去阴影：光照是低频的，模糊 OKLab 的 L 得到光照场再减掉。贴图要的是材质本色，不是材质 × 光
- **`metrics.py`** — SSIM（算在 OKLab 的 L 通道上）、ΔE、`detail`。**这些指标都是面积加权的，没有一个能判断"眼睛还在不在"**，见 ARCHITECTURE §7

### `app/services/layout.py` —— AI 层（语义，不产像素）
一次 vision 调用返回：`face` / `eyes` / `hair_top` / `torso` / `right_arm` / `left_arm` / `legs` 的归一化 bbox + 7 个角色颜色 + 一句描述。输出约 20 个数字。`analyze_photo` **永不抛异常**：网络失败、JSON 坏掉、字段缺失都退化成默认版式。

### `app/services/renderer.py` —— 管线编排
解码到线性光 → 按 bbox 裁剪（`expand_to_aspect` 把框**扩大**到目标宽高比，不是裁掉，否则头顶和下巴会被切掉）→ 预锐化 → 按面选降采样方法（脸用 `dpid`，衣服四肢用 `dominant`）→ **一次全局加权量化**建立唯一调色板 → 补齐照片拍不到的面 → 全部吸附到该调色板 → 打分。

`recolor` 因为"整张皮肤共用一张调色板"而只是字符串替换。

### `app/services/face.py` —— 头部是画出来的
**唯一一处不从照片推导像素的地方**，因为 8×8 下每个五官都小于一个格子，平均永远画不出特征（详见 ARCHITECTURE §5）。结构来自按发型类别生成的模板，眼睛行由 `eyes` bbox 映射，颜色来自调色板角色，照片只负责把区域内的明度变化加回去。眼睛和嘴豁免调制。`head_mode="photo"` 可切回旧的重采样路径做对比。

### `app/services/clothing.py` / `overlay.py` / `templating.py`
`clothing.py` 按服装类别程序化生成上身/手臂/腿的模板（鞋子画到小腿四面，不再只画脚底板）。`overlay.py` 输出第二层（`hat_*`）的头发外沿和眼镜，直接产出带透明的十六进制。`templating.py` 是头和衣服共用的 `paint` + `modulate_by_photo`，豁免名单保护只有两格的小特征。`body_mode="photo"` 切回照片采样（保住胸前图案，失去服装结构）。

### `app/services/shading.py` —— 程序化面
背面/内侧从**同一张调色板**取色，按面朝向做 OKLab 明度偏移 + 柔和的上下渐变。旧的 `flat_fill_with_border`（1px 深色描边）被删掉了——那让每条肢体在游戏里读起来像一个画出来的方框。

### `app/services/skin_map.py` / `skin_assembler.py`
UV 坐标表与 PNG 组装，**按 `scale` 参数化**：1 = 64×64，2 = 128×128（UV 布局尺度无关，所以只是把每个矩形乘个系数）。仍然只认 `{key: 2D hex 数组}`。

### API (`app/routers/skin.py`)
- `POST /api/generate` — multipart 上传 + `model`（classic/slim）+ 可选 `ai_model`；返回 skin_id、palette、roles、metrics
- `POST /api/skin/{id}/recolor` — 换一个调色板颜色，不调 AI、不重渲染
- `GET /api/skin/{id}.png`

## Key Design Decisions

- **AI 不画像素**：语言模型没有像素级空间精度。这是整个重构的前提
- **贴图存 albedo，不存阴影**：去阴影 + 调色板按材质而非明度聚类 + 取簇的高分位明度；朝向明暗不烘进贴图，交给游戏
- **一切在线性光 / OKLab 里做**：不在 sRGB 上平均，不用 HSV 表示明度
- **按内容选降采样方法**：衣服四肢要色块干净（`dominant`）；`dpid` 仍用于 `head_top`
- **分辨率决定算法**：`head_mode`/`body_mode` 默认 `auto` —— scale 1（8×8 脸）必须绘制，scale 2（16×16 脸）改走照片重采样。见 ARCHITECTURE §9
- **128×128 是主产物，64×64 是兜底**：原版 Java 只收 64×64，所以每次都导出两份
- **该采样的采样，该绘制的绘制**：头和衣服都由模板绘制，照片只提供颜色与区域内明暗。管线的每一层都值得问一次这个问题
- **两层都要用**：基础层 + overlay 共 3264 格，只用一半等于浪费一半
- **一张调色板管全身**：材质一致性 + 让改色变成 O(1) 操作
- **语义角色锚定固定槽位**：0=skin_tone … 6=shoe_color
- **离线可跑**：没有 API Key 时用默认版式，测试与本地开发不需要网络
- **Python 3.11+**，所有文件 `from __future__ import annotations`
- **无数据库**：皮肤以 UUID 文件名存在 `skins/`（PNG + 同名 JSON）
- **Classic vs Slim**：唯一区别是手臂 front/back 宽度 4→3px，由 `skin_map.py` 处理

## 改动这个项目时

- 动了 `app/imaging` 任何数值行为 → 先加数值测试，再改实现
- 调渲染参数 → 用 `tools/compare.py`，**同时看数字和图**；只看 SSIM 会把你带向"糊掉眼睛"的方向
- 想加新的语义先验（嘴、眼镜、logo）→ 先读 ARCHITECTURE §5 和 §6，考虑它是不是应该由联合优化自动得出
