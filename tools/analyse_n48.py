"""n=48 参考集研究：人评还原度 vs 社区票数 vs 盲识别 vs 像素指标。

用法：
    python tools/analyse_n48.py <皮肤 PNG 目录>

数据在 data/n48/。皮肤 PNG 本身不入库（受版权角色的同人作品），
按 key.csv 的 slug 列自行取样，或重跑 docs/STUDY_N48.md 里记录的采样流程。

主结果（2026-11-04）：
  评分 × log(票数)        Spearman rho = +0.48   p < 0.001
  盲标认出 / 认不出       平均星级 4.19 / 2.85
  12 个像素指标           全部 |rho| <= 0.22，无一通过 Bonferroni 校正
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

from PIL import Image

HEAD_FRONT = (8, 8, 8, 8)
BODY_FRONT = (20, 20, 8, 12)
LIMB_REGIONS = [(20, 20, 8, 12), (4, 20, 4, 12), (20, 52, 4, 12), (44, 20, 4, 12), (36, 52, 4, 12)]
EDGE_T, FLAT_T, TEX_T = 0.15, 0.004, 0.12
METRICS = [
    "skin_colors",
    "face_colors",
    "face_dark",
    "face_span",
    "face_asym",
    "face_edge",
    "torso_colors",
    "torso_edge",
    "torso_span",
    "flat_frac",
    "tex_frac",
    "struct_frac",
]


def lum(p):
    return (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) / 255


def region(t, b):
    return [[t.getpixel((b[0] + i, b[1] + j)) for i in range(b[2])] for j in range(b[3])]


def flat(g):
    return [p for r in g for p in r]


def edge_density(g, thr=EDGE_T):
    h, w = len(g), len(g[0])
    n = d = 0
    for j in range(h):
        for i in range(w):
            for dj, di in ((0, 1), (1, 0)):
                if j + dj < h and i + di < w:
                    n += 1
                    if abs(lum(g[j][i]) - lum(g[j + dj][i + di])) > thr:
                        d += 1
    return d / n if n else 0.0


def mirror_asym(g):
    h, w = len(g), len(g[0])
    diff = tot = 0
    for j in range(h):
        for i in range(w // 2):
            tot += 1
            if g[j][i][:3] != g[j][w - 1 - i][:3]:
                diff += 1
    return diff / tot if tot else 0.0


def bands(t):
    """把相邻格差分成三档：纯色填充 / 亚阈值纹理 / 结构边。"""
    f = x = e = 0
    for b in LIMB_REGIONS:
        g = region(t, b)
        for j in range(b[3]):
            for i in range(b[2]):
                for dj, di in ((0, 1), (1, 0)):
                    if j + dj < b[3] and i + di < b[2]:
                        p, q = g[j][i], g[j + dj][i + di]
                        d = abs(lum(p) - lum(q))
                        if d <= FLAT_T and p[:3] == q[:3]:
                            f += 1
                        elif d <= TEX_T:
                            x += 1
                        else:
                            e += 1
    n = f + x + e
    return (f / n, x / n, e / n) if n else (0.0, 0.0, 0.0)


def measure(path):
    t = Image.open(path).convert("RGBA")
    head, body = region(t, HEAD_FRONT), region(t, BODY_FRONT)
    hl = [lum(p) for p in flat(head)]
    bl = [lum(p) for p in flat(body)]
    fl, tx, st = bands(t)
    return dict(
        skin_colors=len(set(flat(region(t, (0, 0, 64, 64))))),
        face_colors=len(set(flat(head))),
        face_dark=min(hl),
        face_span=max(hl) - min(hl),
        face_asym=mirror_asym(head),
        face_edge=edge_density(head),
        torso_colors=len(set(flat(body))),
        torso_edge=edge_density(body),
        torso_span=max(bl) - min(bl),
        flat_frac=fl,
        tex_frac=tx,
        struct_frac=st,
    )


def _rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    out = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((x - mb) ** 2 for x in rb))
    rho = num / den if den else 0.0
    t = rho * math.sqrt((n - 2) / max(1e-12, 1 - rho * rho))
    return rho, math.erfc(abs(t) / math.sqrt(2))  # 双尾 p 的正态近似


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    skins = Path(argv[0])
    base = Path(__file__).resolve().parent.parent / "data" / "n48"
    key = {r["code"]: r for r in csv.DictReader(open(base / "key.csv"))}
    blind = {k: v["verdict"] for k, v in json.load(open(base / "blind_labels.json")).items()}
    rate = {k: v["rating"] for k, v in json.load(open(base / "ratings.json")).items()}

    rows = []
    for c in sorted(key):
        f = skins / (c + ".png")
        if not f.exists():
            print(f"缺少 {f}", file=sys.stderr)
            return 2
        rows.append(
            dict(
                code=c,
                rating=rate[c],
                votes=int(key[c]["votes"]),
                blind=blind[c],
                cls=key[c]["class"],
                q=key[c]["query"],
                **measure(f),
            )
        )

    R = [r["rating"] for r in rows]
    print(f"n={len(rows)}  评分分布 " + str({k: R.count(k) for k in range(1, 6)}))

    print("\n① 评分 × 票数")
    rho, p = spearman(R, [math.log10(r["votes"] + 1) for r in rows])
    print(f"   Spearman(评分, log10(票数+1)) = {rho:+.2f}   p≈{p:.4f}")
    for cl in ("high", "low"):
        g = [r["rating"] for r in rows if r["cls"] == cl]
        print(f"   {cl:<5} n={len(g):<3} 均分 {sum(g) / len(g):.2f}")

    print("\n② 评分 × 盲识别")
    for b in sorted({r["blind"] for r in rows}):
        g = [r["rating"] for r in rows if r["blind"] == b]
        print(f"   {b:<12} n={len(g):<3} 均分 {sum(g) / len(g):.2f}")

    print(f"\n③ 评分 × 像素指标（Bonferroni 阈值 p<{0.05 / len(METRICS):.4f}）")
    out = sorted(
        (
            (abs(r_), r_, p_, m)
            for m, (r_, p_) in ((m, spearman(R, [r[m] for r in rows])) for m in METRICS)
        ),
        reverse=True,
    )
    for _, rho, p, m in out:
        mark = "  ***" if p < 0.05 / len(METRICS) else ("  *" if p < 0.05 else "")
        print(f"   {m:<14} rho={rho:+.2f}  p≈{p:.3f}{mark}")

    print("\n④ 同角色组内去均值后（控制角色难度；探索性，未预注册）")
    groups = {}
    for r in rows:
        groups.setdefault(r["q"], []).append(r)
    groups = {k: v for k, v in groups.items() if len(v) >= 4}
    cent = []
    for g in groups.values():
        mr = sum(x["rating"] for x in g) / len(g)
        mm = {m: sum(x[m] for x in g) / len(g) for m in METRICS}
        cent += [{"d": x["rating"] - mr, **{m: x[m] - mm[m] for m in METRICS}} for x in g]
    y = [c["d"] for c in cent]
    out = sorted(
        (
            (abs(r_), r_, p_, m)
            for m, (r_, p_) in ((m, spearman(y, [c[m] for c in cent])) for m in METRICS)
        ),
        reverse=True,
    )
    for _, rho, p, m in out[:4]:
        mark = "  ***" if p < 0.05 / len(METRICS) else ("  *" if p < 0.05 else "")
        print(f"   {m:<14} rho={rho:+.2f}  p≈{p:.3f}{mark}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
