# 词表规格 —— 由手填 8 份 schema 撞出来的缺口

2026-11-16 · schema 冻结于 `data/m6/schemas/` · 见 `docs/PLAN.md` M6

手填的方法：**对着角色原型填，不对着社区皮肤填。**
照着皮肤填等于抄答案，后续盲评失去意义。

下表每一条都是填写过程中真实撞到的、现有 `clothing.py` 无法表达的东西。
`clothing.py` 当前只有 `solid()` 与色块 span，即下表**一条都没有**。

## A · 结构型服装（多数角色需要）

| token | 需要它的角色 | 说明 |
|---|---|---|
| `overalls` | 马里奥 | 围兜 + 肩带 + 纽扣，已有原型实现 |
| `jacket_panel` | 鸣人 | 底色 + 嵌板（橙底黑嵌板），非纯色 |
| `open_vest` | 路飞 | 开襟，中间露出 `inner`（可为 skin） |
| `gi_wrap` | 悟空 | 交襟 V 字，露出 `inner` 内衬 |
| `collar:high` | 鸣人 | 立领，占头部下沿一行 |
| `sash` / `utility_belt` | 路飞、悟空、蝙蝠侠 | 腰部横带 |
| `cuffs` / `trim` | 悟空 | 袖口 / 靴口描边 |
| `zipper` | 鸣人 | 躯干正面一条竖线 |

## B · 跨部件色块分区

| token | 角色 | 说明 |
|---|---|---|
| `bodysplit upper/lower` | 蜘蛛侠 | **上身红、下身蓝，不属于任何单件衣服**。现有 schema 按"件"组织，表达不了这种跨部件分区 |

## C · 徽记（穷举不完，是已知难点）

| token | 角色 | 说明 |
|---|---|---|
| `marks spider` | 蜘蛛侠 | 胸前小徽记 |
| `marks bat` | 蝙蝠侠 | 胸前宽徽记 |
| `marks kanji_circle` | 悟空 | 圆形字符徽记 |
| `emblem:M` on cap | 马里奥 | **帽面上的徽记**，与胸前徽记不同位 |

## D · 头部装备

| token | 角色 | 说明 |
|---|---|---|
| `brimmed_hat` + `band` | 路飞 | 草帽，帽檐需溢出头部轮廓 |
| `headband` + `plate` | 鸣人 | 护额，横跨额头一行，带金属片 |
| `cowl` + `ears:pointed` | 蝙蝠侠 | 头套，**尖耳需突出于头顶之上** |
| `cape covers:back+shoulders` | 蝙蝠侠 | **披风跨部件**：覆盖躯干背面 + 两臂外侧 |

## E · 面部标记

| token | 角色 | 说明 |
|---|---|---|
| `mustache` | 马里奥 | 已有原型；须遵守"深色特征间留浅色断口"规则 |
| `whiskers count:3` | 鸣人 | 双颊各三道细线，6 格预算内极紧 |
| `scar intentional_asymmetry` | 路飞 | **单侧**，须显式标注为有意不对称 |
| `mask_eyes shape:` | 蜘蛛侠、蝙蝠侠 | 面罩眼，形状可选（teardrop / slit） |
| `nose_prominent` | 马里奥 | 鼻子作为可见特征 |

## F · 非人形角色 —— 独立模式，成本最高

皮卡丘没有"衣服"，整个身体就是角色本身。需要：

| token | 说明 |
|---|---|
| `body all` | 全身单一底色（荷马的黄皮肤也需要这条） |
| `marks cheeks shape:circle` | 面部圆形腮红记号 |
| `marks ear_tips` | 耳尖，位于头部覆盖层顶部 |
| `marks back_stripes` | 躯干背面横纹 |
| `appendage tail` | **皮肤贴图没有尾部 UV，无法表达** |

## 待决：皮卡丘做不做

8 个角色里只有它需要 F 类，而 F 类是一套独立模式。
它的门槛又是全场最低（社区中位数 1.5）。

- **做** → 多一套模式的实现成本，换 1 个较容易达标的角色
- **不做** → 判据分母从 8 降到 7，门槛相应改为"7 取 5"

`body all` 这一条无论如何都要做（荷马的黄皮肤需要它），其余 F 类可随皮卡丘一起砍。
