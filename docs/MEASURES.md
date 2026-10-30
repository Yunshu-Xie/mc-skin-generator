# 参考样本测量

`tools/measure.py` 对 64×64 皮肤贴图输出结构指标。
`docs/REFERENCE_MEASURES.csv` 是 n=9 参考集的结果。

**样本文件本身不入库** —— 它们是受版权角色的同人作品（来源：minecraftskins.com）。
仓库里只保留测量数字。复现时按 CSV 的 `sample` 列自行取样本。

`recognisable` 一列是人工判定：3× 缩放下能否认出原型。

## 指标

| 指标 | 含义 |
|---|---|
| `face_darkest` | 面部正面 8×8 的最低相对亮度。**目前唯一零重叠的分隔器** |
| `face_span` | 面部亮度跨度（max − min） |
| `face_asymmetry` | 面部左右镜像不一致的格子比例 |
| `face_edge_density` | 相邻格亮度差 > 0.15 的比例，越高越"碎" |
| `torso_edge_density` | 躯干同上，可视作服装结构的粗略代理 |
| `eye_structure` | `mirrored` / `independent` / `translated_copy`（后者是失误标志） |

## n=9 下站得住的

- **`face_darkest`**：七个可识别样本全在 0.00–0.21，两个失败样本是 0.33 / 0.36，零重叠。
- **`eye_structure == translated_copy`**：只命中失败样本，是"怪"的局部成因。

## n=9 下被证伪的

- **面部对称性**：卡卡西 0.50、鼬 0.38 都是成功样本（不对称出自角色设定），
  而失败样本 mrbeast 是 0.94。规则应为"不对称须有设计理由"，当前指标测不出理由。
- **双层调色板假设**：鼬（躯干 13 色 / 边缘密度 0.31）与失败样本剖面相近，结论不成立。
