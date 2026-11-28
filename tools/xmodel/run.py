"""跨模型实验 runner（OpenRouter）。在你的 Mac 上、仓库根目录运行。

    python -m tools.xmodel.run check                # 检查输入图片和 API key、配置里的模型是否存在
    python -m tools.xmodel.run plan                 # 只估价，不调用（dry run）
    python -m tools.xmodel.run run --yes            # 真正调用；先估价，超预算就不开始
    python -m tools.xmodel.run run --yes --chars ironman --prompts I1 T1   # 冒烟测试：每个模型 1 次
    python -m tools.xmodel.run reconvert            # 转换器改后用已保存的输出重新转换（不花钱）
    python -m tools.xmodel.run gallery              # 重新生成画廊页
    python -m tools.xmodel.run reconvert --skin-scale 1   # 3D 渲染路线改出 64×64 皮肤（不花钱）
    python -m tools.xmodel.run run --mock --yes     # 离线演练：假模型，不联网，用来检查流程
    python -m tools.xmodel.run export-manual        # 给免费网页版准备复制粘贴包
    python -m tools.xmodel.run ingest               # 把网页版拿到的结果入账、转换、进画廊

API key：环境变量，或仓库根目录 .env 里写 OPENROUTER_API_KEY=... / GEMINI_API_KEY=...
（配置里模型写 "provider": "gemini" 的走 Google 直连，其余走 OpenRouter）

规矩（预注册的一部分）：
- 每个 (角色, 提示词, 模型) 只生成一次。模型给了结果就算数，转换失败、拒绝出图也算数，不重抽。
- 只有网络/服务器错误（没拿到结果）才会在下次运行时重试。
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from . import convert as C
from . import layout as L
from . import prompts as P

ROOT = Path(__file__).resolve().parents[2]
API = "https://openrouter.ai/api/v1"
CONFIG = ROOT / "prompts/v1/xmodel.json"


# ---------------------------------------------------------------- 配置与输入


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


KEY_NAMES = {"openrouter": "OPENROUTER_API_KEY", "gemini": "GEMINI_API_KEY"}


def api_key(provider: str = "openrouter") -> str | None:
    name = KEY_NAMES[provider]
    k = os.environ.get(name)
    if k:
        return k.strip()
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(name + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def provider_of(model: dict) -> str:
    return model.get("provider", "openrouter")


def _find(stem: Path) -> Path | None:
    if stem.suffix and stem.exists():
        return stem
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        p = stem.with_suffix(ext)
        if p.exists():
            return p
    return None


def input_paths(cfg: dict) -> tuple[dict, list[str]]:
    """返回 {键: 路径} 和缺失清单。角色参考图的键是 ref:<角色>。"""
    inp, out, missing = cfg["inputs"], {}, []
    for key in [k for k in inp if k != "refs_dir"]:
        p = _find(ROOT / inp[key])
        if p is None:
            missing.append(inp[key] + ("（.png/.jpg/.webp 均可）" if key == "mario_art" else ""))
        else:
            out[key] = p
    for ch in cfg["characters"]:
        p = _find(ROOT / inp["refs_dir"] / ch)
        if p is None:
            missing.append(f"{inp['refs_dir']}/{ch}.png（或 .jpg/.webp）")
        else:
            out[f"ref:{ch}"] = p
    return out, missing


def data_url(img: Image.Image | Path, max_side: int = 1536) -> str:
    im = Image.open(img) if isinstance(img, Path) else img
    im = im.convert("RGBA") if im.mode in ("P", "LA") else im
    if max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        im = bg
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- 任务


@dataclass
class Job:
    char: str
    pid: str
    model: dict
    rep: int = 1  # 同一条件的第几张（配置 reps>1 时，用来估计单张的运气成分）

    @property
    def track(self) -> str:
        return P.TRACK[self.pid]

    @property
    def slug(self) -> str:
        # Windows 文件名不能有 ":"（OpenRouter 免费模型 ID 带 ":free"）
        base = f"{self.char}__{self.pid}__{self.model['id'].replace('/', '_').replace(':', '-')}"
        return base if self.rep == 1 else f"{base}__rep{self.rep}"

    @property
    def calls(self) -> int:
        return 2 if self.pid in P.TWO_ROUNDS else 1

    @property
    def est(self) -> float:
        return self.model.get("est_usd", 0.1) * self.calls


def all_jobs(cfg: dict, chars=None, prompts=None, models=None) -> list[Job]:
    jobs = []
    for ch in cfg["characters"]:
        if chars and ch not in chars:
            continue
        for track, plist, mlist in (
            ("image", cfg["image_prompts"], cfg["image_models"]),
            ("text", cfg["text_prompts"], cfg["text_models"]),
        ):
            for pid in plist:
                if prompts and pid not in prompts:
                    continue
                for m in mlist:
                    if models and not any(x in m["id"] for x in models):
                        continue
                    for rep in range(1, cfg.get("reps", 1) + 1):
                        jobs.append(Job(ch, pid, m, rep))
    return jobs


# ---------------------------------------------------------------- OpenRouter


class ApiError(Exception):
    def __init__(self, status: int | None, msg: str, retryable: bool):
        super().__init__(f"HTTP {status}: {msg}")
        self.status, self.retryable = status, retryable


class OpenRouter:
    def __init__(self, key: str):
        self.key = key

    def _post(self, path: str, body: dict, timeout: int = 360) -> dict:
        req = urllib.request.Request(
            API + path,
            data=json.dumps(body).encode(),
            method="POST",
            headers={
                "Authorization": f"Bearer {self.key}",
                "Content-Type": "application/json",
                "X-Title": "mc-skin-generator",
            },
        )
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:600]
                retry = e.code in (408, 429, 500, 502, 503, 524, 529)
                if not retry or attempt == 3:
                    raise ApiError(e.code, msg, retry) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == 3:
                    raise ApiError(None, str(e), True) from None
            time.sleep(min(60, 4 * 2**attempt) + random.random() * 2)
        raise AssertionError

    def get(self, path: str) -> dict:
        req = urllib.request.Request(API + path, headers={"Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def image(self, model: str, prompt: str, images: list[str], aspect: str, params: dict):
        body = {
            "model": model,
            "prompt": prompt,
            "aspect_ratio": aspect,
            "input_references": [{"type": "image_url", "image_url": {"url": u}} for u in images],
            **params,
        }
        r = self._post("/images", body)
        data = r.get("data") or []
        img = None
        if data and data[0].get("b64_json"):
            img = Image.open(io.BytesIO(base64.b64decode(data[0]["b64_json"])))
            img.load()
        return img, r.get("usage") or {}

    def chat(self, model: str, messages: list, params: dict):
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": 24000,
            "usage": {"include": True},
            **params,
        }
        r = self._post("/chat/completions", body)
        msg = (r.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return content, r.get("usage") or {}


class Gemini:
    """Google Gemini API 直连（AI Studio 的 key）。免费档只有文本模型可用；生图要开计费。"""

    BASE = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, key: str):
        self.key = key

    def _post(self, model: str, body: dict, timeout: int = 360) -> dict:
        req = urllib.request.Request(
            f"{self.BASE}/models/{model}:generateContent",
            data=json.dumps(body).encode(),
            method="POST",
            headers={"x-goog-api-key": self.key, "Content-Type": "application/json"},
        )
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:600]
                # 免费档按分钟限流：429 等一会儿再试
                retry = e.code in (408, 429, 500, 502, 503, 504)
                if not retry or attempt == 3:
                    raise ApiError(e.code, msg, retry) from None
                time.sleep(65 if e.code == 429 else 4 * 2**attempt)
                continue
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == 3:
                    raise ApiError(None, str(e), True) from None
            time.sleep(4 * 2**attempt + random.random() * 2)
        raise AssertionError

    def list_models(self) -> list[str]:
        req = urllib.request.Request(
            f"{self.BASE}/models?pageSize=1000", headers={"x-goog-api-key": self.key}
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            return [
                m["name"].removeprefix("models/") for m in json.loads(r.read()).get("models", [])
            ]

    @staticmethod
    def _parts(content) -> list[dict]:
        if isinstance(content, str):
            return [{"text": content}]
        parts = []
        for p in content:
            if p.get("type") == "text":
                parts.append({"text": p["text"]})
            else:
                url = p["image_url"]["url"]
                head, data = url.split(",", 1)
                parts.append({"inline_data": {"mime_type": head[5:].split(";")[0], "data": data}})
        return parts

    @staticmethod
    def _usage(r: dict) -> dict:
        u = r.get("usageMetadata") or {}
        return {
            "prompt_tokens": u.get("promptTokenCount"),
            "completion_tokens": u.get("candidatesTokenCount"),
            "total_tokens": u.get("totalTokenCount"),
            "cost": None,
        }

    def chat(self, model: str, messages: list, params: dict):
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": self._parts(m["content"]),
            }
            for m in messages
        ]
        r = self._post(model, {"contents": contents, **params})
        parts = ((r.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return text, self._usage(r)

    def image(self, model: str, prompt: str, images: list[str], aspect: str, params: dict):
        content = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": u}} for u in images
        ]
        body = {
            "contents": [{"role": "user", "parts": self._parts(content)}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {"aspectRatio": aspect},
            },
            **params,
        }
        r = self._post(model, body)
        parts = ((r.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        for p in parts:
            d = p.get("inline_data") or p.get("inlineData")
            if d:
                img = Image.open(io.BytesIO(base64.b64decode(d["data"])))
                img.load()
                return img, self._usage(r)
        return None, self._usage(r)


class Router:
    """按模型的 provider 字段把调用分给 OpenRouter 或 Gemini。"""

    def __init__(self, cfg: dict):
        self.provider = {m["id"]: provider_of(m) for m in cfg["image_models"] + cfg["text_models"]}
        self.clients: dict = {}
        for prov in set(self.provider.values()):
            key = api_key(prov)
            if not key:
                raise SystemExit(f"没找到 {KEY_NAMES[prov]}（环境变量或仓库根目录 .env）。")
            self.clients[prov] = OpenRouter(key) if prov == "openrouter" else Gemini(key)

    def image(self, model, *a):
        return self.clients[self.provider[model]].image(model, *a)

    def chat(self, model, *a):
        return self.clients[self.provider[model]].chat(model, *a)


class Mock:
    """离线演练用的假模型：图像轨返回马里奥示例（随机缩放平移），文本轨返回马里奥的 JSON。"""

    def __init__(self, cfg: dict):
        ins, _ = input_paths(cfg)
        k = 2 if "example_128" in ins else 1  # 128 配置用派蒙示例
        self.sheet = Image.open(ins["example_128" if k == 2 else "example"]).convert("RGB")
        self.uv = (
            Image.open(ins["example_uv"]).convert("RGB") if "example_uv" in ins else self.sheet
        )
        self.skin = C.convert_sheet(self.sheet, k)[0]

    def image(self, model, prompt, images, aspect, params):
        time.sleep(0.2)
        src = self.uv if aspect == "1:1" else self.sheet
        s = random.uniform(0.95, 1.0)
        out = Image.new("RGB", src.size, "white")
        out.paste(
            src.resize((int(src.width * s), int(src.height * s))), (random.randint(0, 20),) * 2
        )
        return out, {"cost": 0.0, "mock": True}

    def chat(self, model, messages, params):
        v = L.skin_to_views(self.skin)
        pal, rows = {}, {}
        for name, w in L.VIEWS:
            m = L.figure_mask(name)
            rows[name.lower()] = [
                "".join(
                    pal.setdefault(
                        "#%02X%02X%02X" % tuple(v[name][r, c, :3]),
                        "abcdefghijklmnopqrstuvwxyz"[len(pal) % 26],
                    )
                    if m[r, c]
                    else "."
                    for c in range(w)
                )
                for r in range(L.ROWS)
            ]
        obj = {"palette": {k: h for h, k in pal.items()}, **rows}
        return "Plan: mock.\n```json\n" + json.dumps(obj) + "\n```", {"cost": 0.0, "mock": True}


# ---------------------------------------------------------------- 执行


class Ledger:
    """预算账本：已花 = 日志里所有记录的 cost（没有 cost 的按估价计）；正在跑的按估价预留。"""

    def __init__(self, log: Path, budget: float):
        self.log, self.budget, self.lock = log, budget, threading.Lock()
        self.spent, self.reserved = 0.0, 0.0
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.spent += rec.get("charged", 0.0)

    def reserve(self, amount: float) -> bool:
        with self.lock:
            if self.spent + self.reserved + amount > self.budget:
                return False
            self.reserved += amount
            return True

    def settle(self, reserved: float, rec: dict):
        with self.lock:
            self.reserved -= reserved
            self.spent += rec.get("charged", 0.0)
            with self.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _charged(usage: dict, est: float) -> float:
    c = usage.get("cost")
    return float(c) if isinstance(c, (int, float)) else est


def skin_scale(cfg: dict, pid: str) -> int:
    """转换出的皮肤用几倍分辨率（1 = 64×64，2 = 128×128）。

    四视图 / 展开图 / JSON 的格子数由提示词决定，只能按提示词的倍数转换；
    3D 渲染（R1）与皮肤分辨率无关，配置里的 skin_scale 或命令行 --skin-scale 可以改。"""
    k = P.SCALE.get(pid, 1)
    if P.OUTPUT[pid] == "render":
        return int(cfg.get("skin_scale", k))
    return k


def with_notes(text: str, cfg: dict, char: str) -> str:
    """配置里的 character_notes：为某个角色补一两句必须保留的特征（如"白色贝雷帽"），
    拼在提示词末尾。没写就原样返回，旧实验不受影响。"""
    note = (cfg.get("character_notes") or {}).get(char)
    return f"{text}\n\nCharacter notes (must be kept): {note.strip()}" if note else text


def skin_model(pid: str) -> str:
    """皮肤体型：classic（手臂 4 像素）或 slim（3 像素），由提示词对应的模板决定。"""
    return P.SKIN_MODEL.get(pid, "classic")


def _save_outputs(
    out: Path, stem: str, kind: str, raw, k: int = 1, model: str = "classic"
) -> tuple[Image.Image | None, dict]:
    """保存模型原始输出、转换出的皮肤、皮肤画回的预览。

    3D 渲染的输出另存一份 64×64（*_skin64.png）：原版 Java 只认 64×64，
    而同一张渲染图可以直接按 64 的格子重新取色，不用再调用模型。"""
    if kind == "json":
        (out / f"{stem}.txt").write_text(raw, encoding="utf-8")
    else:
        raw.save(out / f"{stem}.png")
    skin, qc = C.convert(kind, raw, k, model)
    if skin is not None:
        skin.save(out / f"{stem}_skin.png")
        if kind == "render":
            from .convert3d import preview

            preview(skin, model).save(out / f"{stem}_sheet.png")
            if k != 1:
                skin64, _ = C.convert(kind, raw, 1, model)
                skin64.save(out / f"{stem}_skin64.png")
        else:
            L.render_sheet(skin).save(out / f"{stem}_sheet.png")
    return skin, qc


def run_job(job: Job, client, cfg: dict, ins: dict, out: Path, ledger: Ledger, phase: str) -> str:
    est = job.est
    if not ledger.reserve(est):
        return "budget"
    kind = P.OUTPUT[job.pid]
    aspect = cfg["aspect_ratio"].get(kind, cfg["aspect_ratio"]["sheet"])
    params = job.model.get("params", {})
    recs, t0 = [], time.time()

    def imgs(keys, extra):
        urls = []
        for k in keys:
            if k == "ref":
                urls.append(data_url(ins[f"ref:{job.char}"]))
            elif k in extra:
                urls.append(data_url(extra[k]))
            else:
                urls.append(data_url(ins[k]))
        return urls

    def rec(rnd, status, usage=None, qc=None, err=None, http=None, t=0.0):
        return {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "phase": phase,
            "job": job.slug,
            "char": job.char,
            "prompt": job.pid,
            "model": job.model["id"],
            "track": job.track,
            "round": rnd,
            "status": status,
            "http": http,
            "error": err,
            "usage": usage,
            "charged": _charged(usage, job.model.get("est_usd", 0.1)) if usage is not None else 0.0,
            "latency_s": round(t, 1),
            "qc": qc,
        }

    final = "ok"
    try:
        k = P.SCALE.get(job.pid, 1)  # 提示词的布局倍数
        text, keys = P.build_k(job.pid, 1, k)
        text = with_notes(text, cfg, job.char)
        sk = skin_scale(cfg, job.pid)  # 转换出的皮肤倍数
        messages = None
        if job.track == "image":
            raw, usage = client.image(job.model["id"], text, imgs(keys, {}), aspect, params)
        else:
            content = [{"type": "text", "text": text}] + [
                {"type": "image_url", "image_url": {"url": u}} for u in imgs(keys, {})
            ]
            messages = [{"role": "user", "content": content}]
            raw, usage = client.chat(job.model["id"], messages, params)
        t1 = time.time()
        if raw is None or raw == "":
            recs.append(rec(1, "no_output", usage, t=t1 - t0))
            final = "no_output"
        else:
            skin, qc = _save_outputs(
                out,
                job.slug + ("__r1" if job.calls == 2 else ""),
                kind,
                raw,
                sk,
                skin_model(job.pid),
            )
            recs.append(rec(1, "ok" if qc.get("ok") else "convert_fail", usage, qc, t=t1 - t0))
            final = recs[-1]["status"]
            if job.calls == 2:
                if skin is None:
                    final = "r1_unusable"
                else:
                    sheet = L.render_sheet(skin)
                    text2, keys2 = P.build(job.pid, 2)
                    if job.track == "image":
                        raw2, usage2 = client.image(
                            job.model["id"],
                            text2,
                            imgs(keys2, {"round1": raw, "render": sheet}),
                            aspect,
                            params,
                        )
                    else:
                        messages += [
                            {"role": "assistant", "content": raw},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": text2},
                                    {"type": "image_url", "image_url": {"url": data_url(sheet)}},
                                ],
                            },
                        ]
                        raw2, usage2 = client.chat(job.model["id"], messages, params)
                    t2 = time.time()
                    if raw2 is None or raw2 == "":
                        recs.append(rec(2, "no_output", usage2, t=t2 - t1))
                        final = "no_output"
                    else:
                        _, qc2 = _save_outputs(out, job.slug, kind, raw2, sk, skin_model(job.pid))
                        recs.append(
                            rec(
                                2, "ok" if qc2.get("ok") else "convert_fail", usage2, qc2, t=t2 - t1
                            )
                        )
                        final = recs[-1]["status"]
    except ApiError as e:
        # 内容审核拒绝（版权角色等）是模型的结果，不是故障：记为 refused、标记完成、不重抽
        refused = e.status == 400 and any(
            k in str(e) for k in ("moderation", "PROHIBITED", "content_policy", "safety")
        )
        final = "refused" if refused else "api_error"
        recs.append(
            rec(len(recs) + 1, final, None, err=str(e)[:600], http=e.status, t=time.time() - t0)
        )
    except Exception as e:  # noqa: BLE001
        recs.append(rec(len(recs) + 1, "crash", None, err=repr(e)[:600], t=time.time() - t0))
        final = "crash"

    for i, r in enumerate(recs):
        ledger.settle(est if i == 0 else 0.0, r)
    if not recs:
        ledger.settle(est, rec(0, "nothing"))
    # 拿到了模型结果（哪怕转换失败/拒绝）就标记完成，以后不重抽；网络错误不标记，下次重试
    if final not in ("api_error", "crash"):
        (out / f"{job.slug}.done.json").write_text(
            json.dumps({"final": final, "records": recs}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
    return final


def _table(rows: list[list[str]]):
    w = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))


def plan(cfg, jobs, out):
    todo = [j for j in jobs if not (out / f"{j.slug}.done.json").exists()]
    by = {}
    for j in todo:
        k = j.model["id"]
        n, c = by.get(k, (0, 0.0))
        by[k] = (n + j.calls, c + j.est)
    rows = [["模型", "调用次数", "估价 USD"]] + [[k, n, f"{c:.2f}"] for k, (n, c) in by.items()]
    total = sum(c for _, c in by.values())
    rows.append(["合计", sum(n for n, _ in by.values()), f"{total:.2f}"])
    _table(rows)
    ledger = Ledger(out / "log.jsonl", cfg["budget_usd"])
    print(
        f"\n待跑任务 {len(todo)} 个（已完成 {len(jobs) - len(todo)} 个）。"
        f"预算 ${cfg['budget_usd']:.2f}，已花 ${ledger.spent:.2f}，"
        f"剩 ${cfg['budget_usd'] - ledger.spent:.2f}。"
    )
    if total > cfg["budget_usd"] - ledger.spent:
        print(
            "⚠ 估价超过剩余预算：会跑到预算用完为止。"
            "可以提高 budget_usd，或用 --models/--prompts 缩小范围。"
        )
    return todo, total


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "cmd", choices=["check", "plan", "run", "reconvert", "gallery", "export-manual", "ingest"]
    )
    ap.add_argument("--chars", nargs="*")
    ap.add_argument("--prompts", nargs="*")
    ap.add_argument("--models", nargs="*", help="模型 ID 的一部分即可，如 gpt nano")
    ap.add_argument("--yes", action="store_true", help="确认真正调用（花钱）")
    ap.add_argument("--mock", action="store_true", help="离线演练，不联网")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--max-jobs", type=int, help="本次最多跑几个任务（其余下次接着跑）")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument(
        "--skin-scale",
        type=int,
        choices=[1, 2],
        help="3D 渲染路线输出的皮肤分辨率：1 = 64×64，2 = 128×128（默认取配置里的 skin_scale）",
    )
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    if a.skin_scale:
        cfg["skin_scale"] = a.skin_scale
    phase = cfg["phase"] + ("_mock" if a.mock else "")
    out = ROOT / "skins/_runs/xmodel" / phase
    out.mkdir(parents=True, exist_ok=True)
    jobs = all_jobs(cfg, a.chars, a.prompts, a.models)
    ins, missing = input_paths(cfg)

    if a.cmd == "check":
        return check(cfg, missing)
    if a.cmd == "plan":
        plan(cfg, jobs, out)
        return 0
    if a.cmd == "reconvert":
        return reconvert(out, cfg)
    if a.cmd in ("gallery", "ingest", "export-manual"):
        if a.cmd == "export-manual":
            if missing:
                print("缺少输入图片：\n  " + "\n  ".join(missing))
                return 1
            export_manual(cfg, ins, a.chars, a.prompts, out)
            return 0
        if a.cmd == "ingest":
            ingest(out, phase, cfg)
        from .gallery import build_gallery

        print(build_gallery(out, cfg))
        return 0

    # run
    if missing:
        print("缺少输入图片：\n  " + "\n  ".join(missing))
        return 1
    todo, total = plan(cfg, jobs, out)
    if a.max_jobs:
        todo = todo[: a.max_jobs]
        print(f"本次只跑前 {len(todo)} 个。")
    if not todo:
        return 0
    if not a.yes:
        print("\n这是估价。确认要调用就加 --yes 再运行一次。")
        return 0
    if a.mock:
        client = Mock(cfg)
    else:
        client = Router(cfg)
    ledger = Ledger(out / "log.jsonl", cfg["budget_usd"] if not a.mock else 1e9)
    workers = a.workers or cfg.get("workers", 3)
    print(f"\n开始：{len(todo)} 个任务，{workers} 路并行。结果写到 {out.relative_to(ROOT)}/\n")
    counts: dict[str, int] = {}
    lock = threading.Lock()

    def one(job):
        st = run_job(job, client, cfg, ins, out, ledger, phase)
        with lock:
            counts[st] = counts.get(st, 0) + 1
            print(
                f"[{sum(counts.values()):>3}/{len(todo)}] {st:<13} {job.slug}"
                f"   已花 ${ledger.spent:.2f}"
            )

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print("\n汇总：", counts, f"  已花 ${ledger.spent:.2f} / 预算 ${cfg['budget_usd']:.2f}")
    if counts.get("budget"):
        print("有任务因预算不足没跑；提高 budget_usd 后再运行同一命令会接着跑。")
    if counts.get("api_error") or counts.get("crash"):
        print("有任务出错（见 log.jsonl 的 error 字段）；再运行同一命令只会重试这些。")
    from .gallery import build_gallery

    print("画廊：", build_gallery(out, cfg))
    return 0


def check(cfg, missing):
    ok = True
    if missing:
        ok = False
        print("缺少输入图片：\n  " + "\n  ".join(missing))
    else:
        print("输入图片齐全。")
    provs = {provider_of(m) for m in cfg["image_models"] + cfg["text_models"]}
    for prov in sorted(provs):
        key = api_key(prov)
        if not key:
            print(f"\n没找到 {KEY_NAMES[prov]}（环境变量或仓库根目录 .env）。")
            ok = False
            continue
        mine = [("图像", m) for m in cfg["image_models"] if provider_of(m) == prov] + [
            ("文本", m) for m in cfg["text_models"] if provider_of(m) == prov
        ]
        if prov == "gemini":
            try:
                names = set(Gemini(key).list_models())
            except Exception as e:  # noqa: BLE001
                print("\n连不上 Gemini API：", e)
                ok = False
                continue
            print("\nGemini 上配置的模型：")
            for kind, m in mine:
                found = m["id"] in names
                ok &= found
                print(f"  {'✓' if found else '✗ 找不到'}  {kind}  {m['id']}")
            print(
                "  （你的 key 能用的模型："
                + ", ".join(sorted(n for n in names if "gemini" in n))
                + "）"
            )
            continue
        client = OpenRouter(key)
        try:
            models = {m["id"]: m for m in client.get("/models")["data"]}
        except Exception as e:  # noqa: BLE001
            print("\n连不上 OpenRouter：", e)
            ok = False
            continue
        try:
            img_models = {m["id"] for m in client.get("/images/models").get("data", [])}
        except Exception:  # noqa: BLE001
            img_models = set()
        print("\nOpenRouter 上配置的模型：")
        for kind, m in mine:
            if kind == "图像":
                found = m["id"] in models or m["id"] in img_models
                print(f"  {'✓' if found else '✗ 找不到'}  图像  {m['id']}")
            else:
                info = models.get(m["id"])
                found = bool(
                    info and "image" in info.get("architecture", {}).get("input_modalities", [])
                )
                print(
                    f"  {'✓' if found else ('✗ 不能读图' if info else '✗ 找不到')}  文本  {m['id']}"
                )
            ok &= found
        try:
            cr = client.get("/credits")["data"]
            print(f"  账户余额：${cr['total_credits'] - cr['total_usage']:.2f}")
        except Exception:  # noqa: BLE001
            pass
    return 0 if ok else 1


# ---------------------------------------------------------------- 手动通道（免费网页版）


def export_manual(cfg, ins, jobs_chars, prompts, out: Path):
    """给网页版（Gemini App / AI Studio / ChatGPT 免费版…）准备好"复制粘贴包"：

    manual/<角色>__<提示词>/ 里有 prompt.txt 和按顺序编号的图片。把图片按编号顺序上传、粘贴提示词，
    把结果存成 inbox/<角色>__<提示词>__<网页模型名>.png（图像轨）
    或 .txt（文本轨，整段回复），再运行 ingest。
    """
    base = out / "manual"
    n = 0
    for ch in cfg["characters"]:
        if jobs_chars and ch not in jobs_chars:
            continue
        for pid in prompts or cfg["image_prompts"] + cfg["text_prompts"]:
            if pid in P.TWO_ROUNDS:
                continue  # 两轮的要在同一个对话里接着发，手动通道先不做
            text, keys = P.build_k(pid, 1, P.SCALE.get(pid, 1))
            d = base / f"{ch}__{pid}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "prompt.txt").write_text(text, encoding="utf-8")
            for i, k in enumerate(keys, 1):
                src = ins[f"ref:{ch}"] if k == "ref" else ins[k]
                Image.open(src).convert("RGB").save(d / f"image{i}.png")
            n += 1
    (out / "inbox").mkdir(exist_ok=True)
    print(
        f"准备好 {n} 个复制粘贴包：{base.relative_to(ROOT)}/\n"
        f"结果放进 {(out / 'inbox').relative_to(ROOT)}/，"
        "文件名 <角色>__<提示词>__<模型名>.png 或 .txt，然后运行 ingest。"
    )


def ingest(out: Path, phase: str, cfg: dict):
    """把手动拿到的结果（inbox/ 里）当作正式结果入账：转换、写 done.json、记 0 成本。"""
    inbox = out / "inbox"
    n = 0
    for f in sorted(inbox.glob("*")) if inbox.exists() else []:
        parts = f.stem.split("__")
        if len(parts) != 3 or f.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".txt"):
            print("跳过（文件名不对）：", f.name)
            continue
        ch, pid, model = parts
        slug = f"{ch}__{pid}__manual_{model}"
        if (out / f"{slug}.done.json").exists():
            continue
        kind = P.OUTPUT[pid]
        raw = f.read_text(encoding="utf-8") if f.suffix == ".txt" else Image.open(f)
        _, qc = _save_outputs(out, slug, kind, raw, skin_scale(cfg, pid), skin_model(pid))
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "phase": phase,
            "job": slug,
            "char": ch,
            "prompt": pid,
            "model": f"manual/{model}",
            "track": P.TRACK[pid],
            "round": 1,
            "status": "ok" if qc.get("ok") else "convert_fail",
            "usage": {"cost": 0.0, "manual": True},
            "charged": 0.0,
            "latency_s": 0.0,
            "qc": qc,
        }
        with (out / "log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        (out / f"{slug}.done.json").write_text(
            json.dumps({"final": rec["status"], "records": [rec]}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        n += 1
        print(f"{rec['status']:<13} {slug}")
    print(f"入账 {n} 个手动结果。")


def reconvert(out: Path, cfg: dict):
    n = 0
    for p in sorted(out.glob("*.done.json")):
        slug = p.name[: -len(".done.json")]
        pid = slug.split("__")[1]
        kind = P.OUTPUT[pid]
        for stem in (slug, slug + "__r1"):
            src = out / (stem + (".txt" if kind == "json" else ".png"))
            if src.exists():
                raw = src.read_text(encoding="utf-8") if kind == "json" else Image.open(src)
                _, qc = _save_outputs(out, stem, kind, raw, skin_scale(cfg, pid), skin_model(pid))
                (out / f"{stem}.qc.json").write_text(
                    json.dumps(qc, ensure_ascii=False), encoding="utf-8"
                )
                n += 1
    print(f"重新转换 {n} 个输出（质检结果写在 *.qc.json，原日志不改）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
