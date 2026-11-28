import csv
import json
import math

import numpy as np
from PIL import Image

D = "/mnt/user-data/uploads/skins_batch/"
UV = [
    ((8, 8, 8, 8), (40, 8, 8, 8), 4, 0),
    ((20, 20, 8, 12), (20, 36, 8, 12), 4, 8),
    ((44, 20, 4, 12), (44, 36, 4, 12), 0, 8),
    ((36, 52, 4, 12), (52, 52, 4, 12), 12, 8),
    ((4, 20, 4, 12), (4, 36, 4, 12), 4, 20),
    ((20, 52, 4, 12), (4, 52, 4, 12), 8, 20),
]


def front(path):
    t = Image.open(path).convert("RGBA")
    cv = Image.new("RGBA", (16, 32), (0, 0, 0, 0))
    for b, o, dx, dy in UV:
        im = t.crop((b[0], b[1], b[0] + b[2], b[1] + b[3])).copy()
        im.alpha_composite(t.crop((o[0], o[1], o[0] + o[2], o[1] + o[3])))
        cv.alpha_composite(im, (dx, dy))
    a = np.asarray(cv.convert("RGB"), dtype=float) / 255.0
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]  # 亮度通道


def radial_power(g):
    g = g - g.mean()
    F = np.fft.fftshift(np.fft.fft2(g))
    P = np.abs(F) ** 2
    h, w = g.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    # 各向异性网格：按各轴的奈奎斯特归一化后再取半径
    r = np.sqrt(((yy - cy) / (h / 2)) ** 2 + ((xx - cx) / (w / 2)) ** 2)
    nb = 12
    edges = np.linspace(0, r.max() + 1e-9, nb + 1)
    prof = np.array([P[(r >= edges[i]) & (r < edges[i + 1])].sum() for i in range(nb)])
    cent = (edges[:-1] + edges[1:]) / 2
    return prof, cent, r, P


def metrics(path):
    g = front(path)
    prof, cent, r, P = radial_power(g)
    tot = prof.sum() + 1e-12
    p = prof / tot
    # 1 谱斜率（log-log 线性拟合，剔除零能量档）
    m = prof > 0
    slope = (
        np.polyfit(np.log(cent[m] + 1e-9), np.log(prof[m] + 1e-12), 1)[0] if m.sum() > 2 else 0.0
    )
    # 2 半奈奎斯特以上能量占比
    hf = P[r > 0.5].sum() / (P.sum() + 1e-12)
    # 3 谱质心
    centroid = float((p * cent).sum())
    # 4 谱熵
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    return dict(
        spec_slope=float(slope), hf_ratio=float(hf), spec_centroid=centroid, spec_entropy=ent
    )


key = {r["code"]: r for r in csv.DictReader(open("key.csv"))}
rate = {k: v["rating"] for k, v in json.load(open("ratings.json")).items()}
rows = [
    {"code": c, "rating": rate[c], "q": key[c]["query"], **metrics(D + c + ".png")}
    for c in sorted(key)
]


def rank(v):
    s = sorted(range(len(v)), key=lambda i: v[i])
    out = [0.0] * len(v)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]:
            j += 1
        for k in range(i, j + 1):
            out[s[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def sp(a, b):
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((x - mb) ** 2 for x in rb))
    rho = num / den if den else 0.0
    t = rho * math.sqrt((n - 2) / max(1e-12, 1 - rho * rho))
    return rho, math.erfc(abs(t) / math.sqrt(2))


M = ["spec_slope", "hf_ratio", "spec_centroid", "spec_entropy"]
R = [r["rating"] for r in rows]
thr = 0.05 / len(M)
print(f"n={len(rows)}   Bonferroni 阈值 p < {thr:.4f}")
print(f"\n{'指标':<16}{'rho':>8}{'p':>10}   结论")
print("-" * 50)
for m in M:
    rho, p = sp(R, [r[m] for r in rows])
    v = "通过 ***" if p < thr else ("未校正 p<.05 *" if p < 0.05 else "无关")
    print(f"{m:<16}{rho:>+8.2f}{p:>10.3f}   {v}")

print("\n--- 同角色组内去均值（控制角色难度）---")
g = {}
for r in rows:
    g.setdefault(r["q"], []).append(r)
cent = []
for grp in g.values():
    mr = sum(x["rating"] for x in grp) / len(grp)
    mm = {m: sum(x[m] for x in grp) / len(grp) for m in M}
    cent += [{"d": x["rating"] - mr, **{m: x[m] - mm[m] for m in M}} for x in grp]
y = [c["d"] for c in cent]
for m in M:
    rho, p = sp(y, [c[m] for c in cent])
    v = "通过 ***" if p < thr else ("未校正 p<.05 *" if p < 0.05 else "无关")
    print(f"{m:<16}{rho:>+8.2f}{p:>10.3f}   {v}")
json.dump(rows, open("spec_rows.json", "w"))
