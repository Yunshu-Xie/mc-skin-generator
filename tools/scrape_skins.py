#!/usr/bin/env python3
"""批量抓取 minecraftskins.com 的皮肤贴图 + 标题，建成可训练的语料。

关键技巧：列表页的缩略图地址是 uploads/preview-skins/YYYY/MM/DD/<slug>-<id>.png，
真实贴图是同一路径下的 uploads/skins/...。所以一个列表页就能拿到约 58 条
下载地址，不必逐张进详情页。

用法：
    python3 scrape_skins.py --out ~/Downloads/skin_corpus --pages 3
    python3 scrape_skins.py --out ~/Downloads/skin_corpus --pages 10 --queries queries.txt

产出：
    <out>/png/<id>.png        贴图
    <out>/manifest.csv        id, slug, votes, query, url

断点续传：已存在的 png 跳过，重跑只补缺的。
礼貌：每次请求之间 sleep，429 自动退避。站点限流过一次，别调小。
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://www.minecraftskins.com"
UA = "skin-research/1.0 (personal research; low rate)"
# 覆盖面要宽，否则语料全是同一类角色
DEFAULT_QUERIES = [
    "mario",
    "zelda link",
    "spiderman",
    "batman",
    "superman",
    "iron man",
    "naruto",
    "goku",
    "luffy",
    "pikachu",
    "sonic",
    "steve",
    "herobrine",
    "anime girl",
    "anime boy",
    "knight",
    "ninja",
    "pirate",
    "wizard",
    "soldier",
    "astronaut",
    "samurai",
    "vampire",
    "robot",
    "demon slayer",
    "jujutsu kaisen",
    "one piece",
    "pokemon",
    "minecraft youtuber",
    "simpsons",
    "star wars",
    "marvel",
    "dc comics",
    "fortnite",
    "among us",
]
CARD = re.compile(r"uploads/preview-skins/(\d{4}/\d{2}/\d{2})/([a-z0-9\-]+?)-(\d{5,9})\.png")


def fetch(url: str, tries: int = 5) -> bytes:
    delay = 2.0
    for attempt in range(tries):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(delay)
                delay *= 2
                continue
            raise
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def harvest(query: str, pages: int, pause: float) -> list[dict]:
    """从列表页抓 (date, slug, id)，并推出贴图地址。"""
    found, seen = [], set()
    q = urllib.parse.quote(query)
    for sort in ("mostvotedskin", "skin"):  # 高票 + 最新，覆盖质量全距
        for page in range(1, pages + 1):
            url = f"{BASE}/search/{sort}/{q}/{page}/"
            try:
                html = fetch(url).decode("utf-8", "ignore")
            except Exception as e:
                print(f"  ! {url} {e}", file=sys.stderr)
                continue
            hits = CARD.findall(html)
            if not hits:
                break  # 翻到底了
            for date, slug, sid in hits:
                if sid in seen:
                    continue
                seen.add(sid)
                found.append(
                    {
                        "id": sid,
                        "slug": slug,
                        "query": query,
                        "votes": "",
                        "url": f"{BASE}/uploads/skins/{date}/{slug}-{sid}.png",
                    }
                )
            print(f"  {sort} p{page}: +{len(hits)}  (累计 {len(found)})")
            time.sleep(pause)
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pages", type=int, default=3, help="每个查询每种排序翻几页")
    ap.add_argument("--queries", help="每行一个查询词的文件；缺省用内置列表")
    ap.add_argument("--pause", type=float, default=1.2, help="请求间隔秒")
    a = ap.parse_args()

    out = os.path.expanduser(a.out)
    png = os.path.join(out, "png")
    os.makedirs(png, exist_ok=True)
    queries = [ln.strip() for ln in open(a.queries) if ln.strip()] if a.queries else DEFAULT_QUERIES

    print(f"查询 {len(queries)} 个 × 每个最多 {a.pages} 页 × 2 种排序")
    records: dict[str, dict] = {}
    for i, q in enumerate(queries, 1):
        print(f"[{i}/{len(queries)}] {q}")
        for r in harvest(q, a.pages, a.pause):
            records.setdefault(r["id"], r)
    print(f"\n去重后共 {len(records)} 条。开始下载缺失的。")

    todo = [r for r in records.values() if not os.path.exists(os.path.join(png, r["id"] + ".png"))]
    print(f"需要下载 {len(todo)} 张（已有 {len(records) - len(todo)} 张）\n")
    ok = fail = 0
    for n, r in enumerate(todo, 1):
        try:
            data = fetch(r["url"])
            if len(data) < 200 or data[:8] != b"\x89PNG\r\n\x1a\n":
                raise ValueError("不是 PNG")
            open(os.path.join(png, r["id"] + ".png"), "wb").write(data)
            ok += 1
        except Exception as e:
            fail += 1
            print(f"  ! {r['id']} {r['slug']}: {e}", file=sys.stderr)
        if n % 25 == 0:
            print(f"  {n}/{len(todo)}  成功 {ok} 失败 {fail}")
        time.sleep(a.pause + random.uniform(0, 0.4))

    with open(os.path.join(out, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "slug", "query", "votes", "url"])
        w.writeheader()
        for r in records.values():
            if os.path.exists(os.path.join(png, r["id"] + ".png")):
                w.writerow(r)

    have = len(os.listdir(png))
    print(f"\n完成。{png} 里共 {have} 张，清单见 {out}/manifest.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
