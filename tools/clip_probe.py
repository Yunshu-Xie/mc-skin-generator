#!/usr/bin/env python3
"""零训练检验：现成 CLIP 能否度量「这张皮肤像不像某个角色」。

这是对本项目核心结论的下一步检验。STUDY_N48 与 STUDY_SPECTRAL 证明了
16 个**只看皮肤本身**的指标全部与人评无关，解释是「还原度是关系，不是属性」。
CLIP 相似度同时看皮肤和角色名，是关系量——所以它不在被否证之列。

用法（在你自己的 Mac 上）：
    pip install open_clip_torch torch pillow numpy
    python3 clip_probe.py --skins ~/Downloads/skins_batch --ratings ratings.json --key key.csv

两个指标：
  1. 检索准确率：把 8 个角色名当候选，正确那个排第一的比例（随机 = 12.5%）
  2. Spearman(与正确角色名的相似度, 人评星级)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys

import numpy as np
from PIL import Image

UV = [
    ((8, 8, 8, 8), (40, 8, 8, 8), 4, 0),
    ((20, 20, 8, 12), (20, 36, 8, 12), 4, 8),
    ((44, 20, 4, 12), (44, 36, 4, 12), 0, 8),
    ((36, 52, 4, 12), (52, 52, 4, 12), 12, 8),
    ((4, 20, 4, 12), (4, 36, 4, 12), 4, 20),
    ((20, 52, 4, 12), (4, 52, 4, 12), 8, 20),
]
# 角色名用自然语言写全，CLIP 的文本端吃的是句子不是 slug
NAMES = {
    "mario": "Mario from Super Mario Bros, red cap and blue overalls",
    "spiderman": "Spider-Man in his red and blue suit",
    "naruto": "Naruto Uzumaki from the anime Naruto, orange jumpsuit",
    "goku": "Son Goku from Dragon Ball, orange martial arts gi",
    "homer": "Homer Simpson from The Simpsons, yellow skin and white shirt",
    "luffy": "Monkey D. Luffy from One Piece, straw hat and red vest",
    "batman": "Batman in his dark grey suit and cape",
    "pikachu": "Pikachu the yellow Pokemon",
}


def front(path, size=224):
    t = Image.open(path).convert("RGBA")
    cv = Image.new("RGBA", (16, 32), (0, 0, 0, 0))
    for b, o, dx, dy in UV:
        im = t.crop((b[0], b[1], b[0] + b[2], b[1] + b[3])).copy()
        im.alpha_composite(t.crop((o[0], o[1], o[0] + o[2], o[1] + o[3])))
        cv.alpha_composite(im, (dx, dy))
    # 贴到白底方图再最近邻放大：GameTileNet 发现放大能帮到低分辨率识别
    sq = Image.new("RGB", (32, 32), (255, 255, 255))
    sq.paste(cv, (8, 0), cv)
    return sq.resize((size, size), Image.NEAREST)


def _rank(v):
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


def spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((x - mb) ** 2 for x in rb))
    rho = num / den if den else 0.0
    t = rho * math.sqrt((n - 2) / max(1e-12, 1 - rho * rho))
    return rho, math.erfc(abs(t) / math.sqrt(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skins", required=True, help="含 s001.png… 的目录")
    ap.add_argument("--ratings", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--model", default="ViT-B-32")
    ap.add_argument("--pretrained", default="laion2b_s34b_b79k")
    a = ap.parse_args()

    import open_clip
    import torch

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"设备 {dev}，模型 {a.model}/{a.pretrained}")
    model, _, preprocess = open_clip.create_model_and_transforms(a.model, pretrained=a.pretrained)
    tok = open_clip.get_tokenizer(a.model)
    model = model.to(dev).eval()

    key = {r["code"]: r for r in csv.DictReader(open(a.key))}
    rate = {k: v["rating"] for k, v in json.load(open(a.ratings)).items()}
    codes = [c for c in sorted(key) if key[c]["query"] in NAMES and c in rate]
    labels = sorted(NAMES)
    print(f"样本 {len(codes)}，候选角色 {len(labels)}")

    with torch.no_grad():
        txt = model.encode_text(tok([NAMES[lab] for lab in labels]).to(dev))
        txt = txt / txt.norm(dim=-1, keepdim=True)
        ims = torch.stack([preprocess(front(f"{a.skins}/{c}.png")) for c in codes]).to(dev)
        img = model.encode_image(ims)
        img = img / img.norm(dim=-1, keepdim=True)
        sim = (img @ txt.T).cpu().numpy()

    truth = [labels.index(key[c]["query"]) for c in codes]
    top1 = float(np.mean(sim.argmax(1) == np.array(truth)))
    correct_sim = [float(sim[i, truth[i]]) for i in range(len(codes))]
    stars = [rate[c] for c in codes]
    rho, p = spearman(correct_sim, stars)

    print(f"\n① 检索准确率（8 选 1，随机 12.5%）： {top1:.1%}")
    print(f"② Spearman(正确角色相似度, 人评星级)： rho = {rho:+.2f}   p = {p:.4f}")
    print("\n按角色拆：")
    for lab in labels:
        idx = [i for i, c in enumerate(codes) if key[c]["query"] == lab]
        if not idx:
            continue
        acc = np.mean(sim[idx].argmax(1) == labels.index(lab))
        print(
            f"  {lab:<11} n={len(idx):<3} 检索对 {acc:.0%}   "
            f"均分 {np.mean([stars[i] for i in idx]):.1f}"
        )
    json.dump(
        {"codes": codes, "labels": labels, "sim": sim.tolist(), "top1": top1, "rho": rho, "p": p},
        open("clip_probe_result.json", "w"),
    )
    print("\n结果已存 clip_probe_result.json —— 发我即可")


if __name__ == "__main__":
    sys.exit(main())
