"""原创角色的参考立绘（README 示例用，避免任何版权角色）。

由同一个生图模型按文字描述生成，每个角色只生成一张，不挑选。

    python -m tools.xmodel.originals          # 生成到 skins/_runs/xmodel/inputs/refs/<名字>.png
    python -m tools.xmodel.originals --plan   # 只列出要生成的角色与估价
"""

from __future__ import annotations

import argparse
import json

from .run import ROOT, OpenRouter, api_key

MODEL = "bytedance-seed/seedream-5-5"
EST_USD = 0.08

STYLE = (
    "Full-body character design illustration of an original character, standing in a relaxed "
    "front-facing pose with arms slightly away from the body, whole figure visible from head to "
    "feet, plain white background, clean anime-inspired game art style, no text."
)

CHARACTERS = {
    "orig_knight": "A young knight with short messy red hair and green eyes, wearing polished "
    "silver plate armour with a blue tabard showing a simple white star, brown leather belt and "
    "boots, no helmet, no weapon.",
    "orig_astronaut": "A cheerful young woman astronaut with a dark brown bob haircut, wearing a "
    "bright orange spacesuit with white shoulder panels, a small round mission patch on the chest, "
    "grey gloves and chunky white boots, helmet off.",
    "orig_wizard": "An old wizard with a long white beard and bushy eyebrows, wearing a deep blue "
    "robe with gold trim and a pointed blue hat with a gold band, a brown rope belt and simple "
    "brown shoes, no staff.",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    out = ROOT / "skins/_runs/xmodel/inputs/refs"
    todo = {k: v for k, v in CHARACTERS.items() if not (out / f"{k}.png").exists()}
    print(f"{len(todo)} 个待生成，估价 ${EST_USD * len(todo):.2f}：{', '.join(todo) or '无'}")
    if a.plan or not todo:
        return
    key = api_key("openrouter")
    if not key:
        raise SystemExit("没找到 OPENROUTER_API_KEY")
    client = OpenRouter(key)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    for name, desc in todo.items():
        img, usage = client.image(MODEL, f"{STYLE} {desc}", [], "2:3", {"resolution": "2K"})
        if img is None:
            print(f"  {name}: 没有返回图片")
            continue
        img.convert("RGB").save(out / f"{name}.png")
        log.append({"name": name, "prompt": f"{STYLE} {desc}", "model": MODEL, "usage": usage})
        print(f"  {name}: ok  ${usage.get('cost', '?')}")
    with open(out / "originals_log.jsonl", "a", encoding="utf-8") as f:
        for r in log:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
