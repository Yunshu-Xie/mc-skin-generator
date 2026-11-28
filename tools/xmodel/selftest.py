"""Claude 自测：让"冷启动"的子任务（看不到对话、笔记、记忆）按与 API 模型相同的提示词作答。

prepare：为每次运行建一个中性编号的目录 runs/rNN/，
         放 image1..4.png 和 task.txt（发给子任务的完整文字）。
collect：读回各目录的 answer.txt，用同一个转换器出皮肤，汇总成 selftest.json。

子任务拿到的文字 = 一段固定的"怎么读图、写到哪"说明 + 与 API 完全相同的提示词。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from . import convert as C
from . import layout as L
from . import prompts as P

WRAP = """This is a standalone task. The request below comes with {n} attached images,
provided as files. Read each one with the Read tool, in this order:
{images}
Then answer the request exactly as you would if the images had been attached to
the message. Write your complete reply — everything you would say, nothing else —
to {answer} with the Write tool.

Use only the Read tool on those {n} image files and the Write tool on that one
answer file. Do not open any other file, run commands or search. When the file
is written, reply with the single word: done.

--- request ---
{prompt}"""

WRAP_R2 = """Here is one more image for the same request, provided as a file:
Image 5: {image}
Read it with the Read tool, then answer the message below. Write your complete
reply to {answer} with the Write tool (same rules as before), then reply: done.

--- message ---
{prompt}"""


def prepare(plan: list[dict], ins: dict, root: Path) -> list[dict]:
    """plan 每项 {char, pid, model, rep}。返回带目录和发给子任务文字的清单
    （顺序已打乱，编号不透露条件）。"""
    rng = np.random.default_rng(20261122)
    order = rng.permutation(len(plan))
    out = []
    for k, i in enumerate(order, 1):
        item = dict(plan[i])
        d = root / f"r{k:02d}"
        d.mkdir(parents=True, exist_ok=True)
        text, keys = P.build_k(item["pid"], 1, item.get("k", 1))
        lines = []
        for j, key in enumerate(keys, 1):
            src = ins[f"ref:{item['char']}"] if key == "ref" else ins[key]
            dst = d / f"image{j}.png"
            Image.open(src).convert("RGB").save(dst)
            lines.append(f"Image {j}: {dst}")
        task = WRAP.format(
            n=len(keys), images="\n".join(lines), answer=d / "answer.txt", prompt=text
        )
        (d / "task.txt").write_text(task, encoding="utf-8")
        item.update(run=d.name, dir=str(d))
        out.append(item)
    (root / "plan.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def round2_task(item: dict) -> str:
    """T3 第二轮：把第一轮的结果画回四视图作为 Image 5，发给同一个子任务。"""
    d = Path(item["dir"])
    skin, _ = C.convert_json((d / "answer.txt").read_text(encoding="utf-8"))
    (d / "answer.txt").rename(d / "answer_r1.txt")
    L.render_sheet(skin).save(d / "image5.png")
    text, _ = P.build("T3", 2)
    return WRAP_R2.format(image=d / "image5.png", answer=d / "answer.txt", prompt=text)


def _agreement(a: Image.Image, b: Image.Image, tol: int = 40) -> float:
    """两张皮肤在人物格上"颜色差不多"（各通道差 ≤ tol）的比例：同一模型两次作答的稳定性。"""
    G = L.geo(a.size[0] // 64)
    va, vb = G.skin_to_views(a), G.skin_to_views(b)
    same = total = 0
    for n, _ in G.VIEWS:
        m = G.figure_mask(n)
        d = np.abs(va[n][..., :3].astype(int) - vb[n][..., :3].astype(int)).max(-1)[m]
        same += int((d <= tol).sum())
        total += int(m.sum())
    return same / total


def collect(root: Path, usage: dict) -> list[dict]:
    """usage：{run: {"tokens": .., "seconds": ..}}，从子任务的返回里抄来。"""
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    for item in plan:
        d = Path(item["dir"])
        ans = d / "answer.txt"
        if not ans.exists():
            item.update(status="no_answer", qc={})
            continue
        k = item.get("k", 1)
        skin, qc = C.convert_json(ans.read_text(encoding="utf-8"), k)
        item.update(
            status="ok" if qc.get("ok") else "convert_fail", qc=qc, **usage.get(item["run"], {})
        )
        if skin is not None:
            skin.save(d / "skin.png")
            L.geo(k).render_sheet(skin).save(d / "sheet.png")
    # 稳定性：同一 (角色, 提示词, 模型) 的两次作答
    by = {}
    for it in plan:
        if (Path(it["dir"]) / "skin.png").exists():
            by.setdefault((it["char"], it["pid"], it["model"]), []).append(it)
    for key, its in by.items():
        if len(its) == 2:
            a = _agreement(
                Image.open(Path(its[0]["dir"]) / "skin.png"),
                Image.open(Path(its[1]["dir"]) / "skin.png"),
            )
            for it in its:
                it["agreement_with_repeat"] = round(a, 3)
    (root / "selftest.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return plan


if __name__ == "__main__":
    print(__doc__)
    sys.exit(0)
