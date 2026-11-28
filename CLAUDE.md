# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

角色图 → Minecraft 皮肤。生图模型（OpenRouter 上的 Seedream 5.5）给一个**固定机位的灰色 3D 人物**上色，
`tools/xmodel/convert3d.py` 按已知机位把每个像素回投到皮肤格子，得到 128×128 皮肤（另附 64×64）。
classic（手臂 4 像素）与 slim（3 像素）两种体型。思路借鉴 BLOCK（arXiv 2603.03964），第二步换成确定性的几何回投。

路线演变和失败原因见 `docs/ROUTES.md`。更早的照片管线（`app/`）和四视图 / 展开图实验已删除，
保存在 git 标签 `archive/pre-cleanup-2026-11-28`。

## Common Commands

```bash
pip install -e ".[dev]"                     # 依赖只有 numpy、Pillow；开发再加 pytest、ruff

# 生图（需要 .env 里的 OPENROUTER_API_KEY；每次约 $0.067，被内容审核拒绝不收费）
python3 -m tools.xmodel.run check     --config prompts/v1/xmodel_render.json
python3 -m tools.xmodel.run plan      --config prompts/v1/xmodel_render.json   # 只估价
python3 -m tools.xmodel.run run       --config prompts/v1/xmodel_render.json --yes
python3 -m tools.xmodel.run run       --config prompts/v1/xmodel_render.json --mock --yes  # 离线演练
python3 -m tools.xmodel.run reconvert --config prompts/v1/xmodel_render.json --skin-scale 1  # 改出 64×64
python3 -m tools.xmodel.render3d template prompts/v1/template_render.png        # 重新生成模板（--slim）
python3 -m tools.xmodel.render3d example 皮肤.png 输出.png                       # 示例渲染图（--slim）

pytest
ruff check . && ruff format .
```

## Architecture（`tools/xmodel/`）

- **`render3d.py`** — 玩家模型（头 8³、身体 8×12×4、四肢 4×12×4 / slim 3×12×4，单位 = 64 皮肤的 1 像素）
  的正交渲染器。双格：前右斜侧 + 后左斜侧，默认 yaw 30° / pitch 20°。渲染时同时输出每个像素对应的皮肤格子（ID 图）
- **`convert3d.py`** — 生成图剪影对齐模板（缩放 + 平移，IoU 最大）→ 按 ID 图只取格子中心像素的中位数、
  除掉模板的固定明暗 → 部分被挡的面从同一面最近的格子补，整面看不见的面（四肢内侧、身体侧面、底面，约 32%）
  用相邻可见面的边缘色补
- **`prompts.py`** — 提示词全文（唯一正本）：`R1`（classic）、`R1S`（slim），以及每个提示词附带的图片键名
- **`run.py`** — 实验驱动：估价、并行调用、预算上限、拒绝记录（内容审核拒绝记为 `refused`，不重跑）、
  `character_notes`（给角色追加必须保留的特征）、`skin_scale`（1 = 64，2 = 128，默认 2 并另存 `*_skin64.png`）
- **`gallery.py`** — 每轮结果的 HTML 总览页
- 配置在 `prompts/v1/xmodel_*.json`；输出写到 `skins/_runs/xmodel/<phase>/`（被 gitignore）

`tools/` 下其余脚本（`measure.py`、`analyse_n48.py`、`spectral.py`、`clip_probe.py`、`scrape_skins.py`）
是 10～11 月测量研究的工具，对应 `docs/STUDY_*.md`、`docs/PREREG_*.md` 和 `data/`。

## Key Design Decisions

- **模型只上色，几何交给算法**：模型画摊平的四视图时会把侧面画成侧脸；改成固定机位 3D 渲染后，
  侧面和接缝由几何保证
- **不重抽**：每个条件只生成一次，转换失败、被拒都算结果；比较只在同一轮内做（评分者会跨会话漂移）
- **版权**：参考图、社区皮肤、生成结果都不进仓库（`skins/` 整个被 gitignore）
- **Python 3.11+**，所有文件 `from __future__ import annotations`

## 改动这个项目时

- 动了 `render3d.py` / `convert3d.py` → 先跑 `pytest`（渲染↔皮肤往返测试要求可见格子全部还原）
- 改提示词 → 新建一个提示词编号，不要改已跑过的；配置里写清这一轮改了什么
- 花钱的运行先 `plan` 估价
