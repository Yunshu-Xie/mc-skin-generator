# 待测模型表 · 注册清单

2026-11-18 · 价格与型号以注册后控制台为准（来源多为第三方汇总，跑之前用 dry-run 核对）

## 只需注册 2–3 个账号

| 顺序 | 账号 | 覆盖哪些模型 | 充值建议 | 备注 |
|---|---|---|---|---|
| 1 | **OpenRouter**（openrouter.ai） | GPT Image 2.6 / 2.5、Nano Banana 2.1 / 2 Lite、Seedream 5.5、MAI-Image-2.6，外加文本轨所有大模型 | $20 | 预充值 = 天然预算上限；绕开 OpenAI 直连要求的组织身份验证 |
| 2 | **fal.ai** | FLUX.2 pro、Qwen Image Edit、Kling Image O3 | $10 | 预充值 |
| 3 | MiniMax 开放平台（可选） | MiniMax H3-Image | $5 | 最多 16 张参考图，按 token 计价、很便宜 |

不需要单独注册 OpenAI / Google / BytePlus / Azure，除非 OpenRouter 上某个模型不支持多图输入。

## 图像轨（在模板上直接画）

| 优先级 | 模型 | 平台与 ID | 单张成本（约） | 多图输入 | 为什么测 |
|---|---|---|---|---|---|
| A | GPT Image 2.6 Sunburst | OpenRouter `openai/gpt-image-2.6-sunburst` | 按 token：图出 $30/M，1536×1024 约 $0.05–0.25 | 支持 | 榜单第 1；朋友的结果就是 GPT 系 |
| A | Nano Banana 2.1 | OpenRouter `google/gemini-nano-banana-2.1` | 1K 约 $0.03 | 最多 14 张 | 榜单第 9，价格减半，参考图上限高 |
| A | Seedream 5.5 | OpenRouter `bytedance-seed/seedream-5-5` | 约 $0.02 | 待核 | 榜单前 10 里最便宜；11 月 9 日新发 |
| A | MAI-Image-2.6 | OpenRouter `microsoft/mai-image-2.6` | 按 token：图出 $38/M | 最多 5 张 | 榜单第 10；2.7 预览版暂未上 OpenRouter |
| B | GPT Image 2.5 Flare | OpenRouter `openai/gpt-image-2.5-flare` | 同 GPT 费率，更快 | 支持 | 测"快档"是否够用（2.6 Flare 若上架则替换） |
| B | Nano Banana 2 Lite | OpenRouter `google/gemini-3.1-flash-lite-image` | 约 $0.03 | 待核 | 预算档对照 |
| B | FLUX.2 pro (edit) | fal.ai | 约 $0.045 | 待核 | 开源系代表，非大模型原生生图 |
| B | Qwen Image Edit Plus | fal.ai | 约 $0.03 | 支持多图 | 中文模型代表 |
| B | Kling Image O3 | fal.ai `fal-ai/kling-image/o3/image-to-image` | $0.028 | 最多 10 张 | Kling 4.0 图像版暂无公开 API |
| B | MiniMax H3-Image | MiniMax 官方 `MiniMax-H3-Image` | 极低（token 计价） | 最多 16 张 | 榜单第 13；11 月 10 日新发 |
| C | GPT Image 2 | OpenRouter `openai/gpt-image-2` | 同 GPT 费率 | 支持 | 旧版基线，看版本升级带来多少 |
| C | Seedream 5.0 Flash | OpenRouter `bytedance-seed/seedream-5-0-flash` | $0.018 | 待核 | 最便宜档 |

## 文本轨（输出像素 JSON）

全部走 OpenRouter，不用另外注册：每家旗舰文本模型各一个（Anthropic / OpenAI / Google），需能读图。具体型号在跑之前从 OpenRouter 模型列表里定。

## 筛选轮预算

开发集 4 角色 × 5 个提示词 + I3 第二轮 ≈ 每个图像模型 24 次调用。
A 档 4 个模型 ≈ $5–15；全上 A+B ≈ $10–25。正式跑前 runner 会先 dry-run 出估价，你确认后再调用。

## 安全

- API key 只放在 Mac 本机的 `.env`（已在 .gitignore），不要贴进聊天或沙盒。
- 两个平台都用预充值，不绑定自动续费。

## 来源

- Artificial Analysis 图像编辑榜（2026-11-17 快照）
- https://openrouter.ai/collections/image-models
- https://ai.google.dev/gemini-api/docs/models/gemini-nano-banana-2.1
- https://braindetox.kr/en/posts/openai_images_2_6_gif_editing.html
- https://www.llmreference.com/model/seedream-v5.5/byteplus
- https://openrouter.ai/microsoft/mai-image-2.6
- https://www.llmreference.com/model/minimax-h3-image/minimax-api
- https://fal.ai/models/fal-ai/kling-image/o3/image-to-image/llms.txt

## 怎么跑（2026-11-19 起：先只用 OpenRouter）

代码在 `tools/xmodel/`，配置在 `prompts/v1/xmodel.json`（模型、角色、提示词、预算 `budget_usd`）。

准备：
1. 仓库根目录 `.env` 写一行 `OPENROUTER_API_KEY=sk-or-...`
2. 放 5 张图到 `skins/_runs/xmodel/inputs/`（该目录不进 git）：
   `refs/ironman.png`、`refs/tanjiro.png`、`refs/miku.png`、`refs/harry.png`（全身、正面、清晰的官方形象图），`mario_art.png`（马里奥官方全身图）。

命令（仓库根目录）：

| 命令 | 作用 | 花钱 |
|---|---|---|
| `python3 -m tools.xmodel.run check` | 查输入图、key、配置里的模型 ID 是否存在、账户余额 | 否 |
| `python3 -m tools.xmodel.run plan` | 估价 | 否 |
| `python3 -m tools.xmodel.run run --yes --chars ironman --prompts I1 T1` | 冒烟测试：每个模型 1 次，约 $0.7 | 是 |
| `python3 -m tools.xmodel.run run --yes` | 全部筛选轮，约 $15 | 是 |
| `python3 -m tools.xmodel.run run --mock --yes` | 离线演练（假模型） | 否 |
| `python3 -m tools.xmodel.run gallery` / `reconvert` | 重做画廊页 / 用新转换器重转已有输出 | 否 |

结果在 `skins/_runs/xmodel/screen/`：每个任务有模型原始输出、`_skin.png`（64×64 皮肤）、`_sheet.png`（皮肤画回四视图）、`.done.json`；`log.jsonl` 记录每次调用的花费/耗时/错误；`gallery.html` 一页看全部。

规矩：每个 (角色, 提示词, 模型) 只生成一次，拿到结果就算数（转换失败、拒绝也算），不重抽；只有网络/服务器错误会在下次运行时重试。预算按 OpenRouter 返回的实际 cost 记账，跑到上限自动停。

转换器质检（= 选择规则里的"解析成功"）：四视图/展开图要求人物格内平涂 ≥90% 且未上色 ≤15%；JSON 要求缺色格 ≤15% 且行宽错误 ≤4 处。已知盲区：整体错开恰好一格时质检看不出来，要在画廊里目视。
