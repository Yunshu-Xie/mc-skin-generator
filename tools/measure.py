"""皮肤设计特征测量 —— 对任意 64x64 皮肤贴图输出可比较的结构指标。

用法:
    python tools/measure.py a.png=马里奥 b.png=野兽先生 [--csv out.csv]

指标说明见 docs/MEASURES.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

HEAD_FRONT = (8, 8, 8, 8)
BODY_FRONT = (20, 20, 8, 12)
EDGE_THRESHOLD = 0.15


def lum(p) -> float:
    return (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) / 255


def region(img, box):
    x, y, w, h = box
    return [[img.getpixel((x + i, y + j)) for i in range(w)] for j in range(h)]


def flat(grid):
    return [p for row in grid for p in row]


def edge_density(grid, threshold: float = EDGE_THRESHOLD) -> float:
    h, w = len(grid), len(grid[0])
    pairs = hits = 0
    for j in range(h):
        for i in range(w):
            for dj, di in ((0, 1), (1, 0)):
                if j + dj < h and i + di < w:
                    pairs += 1
                    if abs(lum(grid[j][i]) - lum(grid[j + dj][i + di])) > threshold:
                        hits += 1
    return hits / pairs if pairs else 0.0


def mirror_asymmetry(grid) -> float:
    h, w = len(grid), len(grid[0])
    diff = total = 0
    for j in range(h):
        for i in range(w // 2):
            total += 1
            if grid[j][i][:3] != grid[j][w - 1 - i][:3]:
                diff += 1
    return diff / total if total else 0.0


def eye_structure(grid) -> str:
    """左右眼是镜像、各自独立，还是平移复制(失误的标志)。"""
    left = [grid[j][i][:3] for j in range(2, 5) for i in range(1, 4)]
    right = [grid[j][i][:3] for j in range(2, 5) for i in range(4, 7)]
    mirrored = [grid[j][i][:3] for j in range(2, 5) for i in range(6, 3, -1)]
    if left == right and left != mirrored:
        return "translated_copy"
    return "mirrored" if left == mirrored else "independent"


def measure(path: str) -> dict:
    img = Image.open(path).convert("RGBA")
    head = region(img, HEAD_FRONT)
    body = region(img, BODY_FRONT)
    head_lum = [lum(p) for p in flat(head)]
    body_lum = [lum(p) for p in flat(body)]
    return {
        "skin_colors": len(set(flat(region(img, (0, 0, 64, 64))))),
        "face_colors": len(set(flat(head))),
        "face_darkest": round(min(head_lum), 3),
        "face_span": round(max(head_lum) - min(head_lum), 3),
        "face_asymmetry": round(mirror_asymmetry(head), 3),
        "face_edge_density": round(edge_density(head), 3),
        "torso_colors": len(set(flat(body))),
        "torso_edge_density": round(edge_density(body), 3),
        "torso_span": round(max(body_lum) - min(body_lum), 3),
        "eye_structure": eye_structure(head),
    }


FIELDS = [
    "sample",
    "skin_colors",
    "face_colors",
    "face_darkest",
    "face_span",
    "face_asymmetry",
    "face_edge_density",
    "torso_colors",
    "torso_edge_density",
    "torso_span",
    "eye_structure",
]


def main(argv: list[str]) -> int:
    csv_out = None
    if "--csv" in argv:
        k = argv.index("--csv")
        csv_out = argv[k + 1]
        argv = argv[:k] + argv[k + 2 :]
    if not argv:
        print(__doc__)
        return 1

    rows = []
    for arg in argv:
        path, _, label = arg.partition("=")
        rows.append({"sample": label or Path(path).stem, **measure(path)})

    widths = {f: max(len(f), *(len(str(r[f])) for r in rows)) for f in FIELDS}
    print(" | ".join(f.ljust(widths[f]) for f in FIELDS))
    print("-+-".join("-" * widths[f] for f in FIELDS))
    for r in rows:
        print(" | ".join(str(r[f]).ljust(widths[f]) for f in FIELDS))

    if csv_out:
        import csv

        with open(csv_out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {csv_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
