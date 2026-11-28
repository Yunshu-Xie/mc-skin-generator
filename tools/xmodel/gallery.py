"""把一轮结果做成一页 HTML：每个角色一块，行 = 提示词，列 = 模型。

每格上半是模型原始输出，下半是"转换后的皮肤画回四视图"——下半才是进游戏的样子。
页首是每个模型、每个提示词的成功率与花费。图片用相对路径，页面放在结果目录里直接打开。
"""

from __future__ import annotations

import html
import json
from collections import defaultdict
from pathlib import Path


def _load(out: Path) -> list[dict]:
    rows = []
    for p in sorted(out.glob("*.done.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        recs = d["records"]
        last = recs[-1] if recs else {}
        rows.append(
            {
                "slug": p.name[: -len(".done.json")],
                "final": d["final"],
                "char": last.get("char"),
                "prompt": last.get("prompt"),
                "model": last.get("model"),
                "cost": sum(r.get("charged", 0.0) for r in recs),
                "latency": sum(r.get("latency_s", 0.0) for r in recs),
                "qc": last.get("qc") or {},
                "calls": len(recs),
                "rep": int(p.name.split("__rep")[1].split(".")[0]) if "__rep" in p.name else 1,
            }
        )
    return rows


def _summary(rows, key):
    agg = defaultdict(lambda: [0, 0, 0.0, 0.0])
    for r in rows:
        a = agg[r[key]]
        a[0] += 1
        a[1] += r["final"] == "ok"
        a[2] += r["cost"]
        a[3] += r["latency"]
    lines = [
        f"<tr><th>{html.escape(key)}</th><th>任务</th><th>转换成功</th><th>花费</th><th>平均耗时</th></tr>"
    ]
    for k, (n, ok, c, t) in sorted(agg.items()):
        lines.append(
            f"<tr><td>{html.escape(str(k))}</td><td>{n}</td><td>{ok}/{n} ({ok / n:.0%})</td>"
            f"<td>${c:.2f}</td><td>{t / n:.0f}s</td></tr>"
        )
    return "<table>" + "".join(lines) + "</table>"


def build_gallery(out: Path, cfg: dict) -> str:
    rows = _load(out)
    models = [m["id"] for m in cfg["image_models"] + cfg["text_models"]]
    models += sorted({r["model"] for r in rows} - set(models))  # 手动通道的"模型"
    prompts = cfg["image_prompts"] + cfg["text_prompts"]
    idx = {(r["char"], r["prompt"], r["model"], r["rep"]): r for r in rows}
    reps = cfg.get("reps", 1)
    total = sum(r["cost"] for r in rows)

    def cell(r):
        if r is None:
            return "<td class=empty>—</td>"
        s = r["slug"]
        raw = f"{s}.txt" if r["prompt"].startswith("T") else f"{s}.png"
        top = (
            f"<a href='{raw}'><img src='{raw}' loading=lazy></a>"
            if raw.endswith(".png")
            else f"<a href='{raw}'>回复原文</a>"
        )
        bottom = (
            f"<a href='{s}_skin.png'><img src='{s}_sheet.png' loading=lazy></a>"
            if (out / f"{s}_sheet.png").exists()
            else "<div class=fail>无皮肤</div>"
        )
        qc = r["qc"]
        badge = "ok" if r["final"] == "ok" else "bad"
        info = (
            f"平涂 {qc.get('uniform_cells', '–')} · 色数 {qc.get('n_colours', '–')}" if qc else ""
        )
        return (
            f"<td><div class='st {badge}'>{html.escape(r['final'])} · ${r['cost']:.3f}"
            f" · {r['latency']:.0f}s</div>"
            f"{top}{bottom}<div class=qc>{info}</div></td>"
        )

    blocks = []
    for ch, name in cfg["characters"].items():
        head = "".join(f"<th>{html.escape(m)}</th>" for m in models)
        body = []
        for p in prompts:
            for rep in range(1, reps + 1):
                cells = [idx.get((ch, p, m, rep)) for m in models]
                if all(c is None for c in cells):
                    continue
                label = p if reps == 1 else f"{p} #{rep}"
                body.append(f"<tr><th>{label}</th>{''.join(cell(c) for c in cells)}</tr>")
        if body:
            blocks.append(
                f"<h2>{html.escape(name)}</h2><div class=scroll><table class=grid>"
                f"<tr><th></th>{head}</tr>{''.join(body)}</table></div>"
            )

    page = f"""<!DOCTYPE html><html lang=zh><meta charset=utf-8>
<title>xmodel · {html.escape(cfg["phase"])}</title>
<style>
body{{font:14px -apple-system,system-ui,sans-serif;margin:24px;color:#222}}
table{{border-collapse:collapse;margin:8px 0 20px}}
td,th{{border:1px solid #ddd;padding:4px 8px;vertical-align:top}}
.grid img{{width:300px;display:block;image-rendering:pixelated;margin:2px 0}}
.grid td{{width:304px}} .scroll{{overflow-x:auto}} .empty{{color:#bbb;text-align:center}}
.st{{font-size:12px;padding:2px 4px;border-radius:3px}}
.ok{{background:#e6f4ea}} .bad{{background:#fce8e6}}
.qc{{font-size:11px;color:#777}} .fail{{color:#b00;padding:20px 0}}
</style>
<h1>跨模型实验 · {html.escape(cfg["phase"])}</h1>
<p>共 {len(rows)} 个任务，花费 ${total:.2f}。<br>
每格：上 = 模型原始输出，下 = 转换后的皮肤画回四视图（点开是皮肤文件）。</p>
<h3>按模型</h3>{_summary(rows, "model")}
<h3>按提示词</h3>{_summary(rows, "prompt")}
{"".join(blocks)}
</html>"""
    path = out / "gallery.html"
    path.write_text(page, encoding="utf-8")
    return str(path)
