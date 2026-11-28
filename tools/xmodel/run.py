"""生图实验驱动（OpenRouter）：角色图 → 模型给固定机位的 3D 人物上色 → 回投成皮肤。
在仓库根目录运行。

    python -m tools.xmodel.run check   --config prompts/v1/xmodel_render.json   # 检查输入和 key
    python -m tools.xmodel.run plan    --config ...                # 只估价，不调用
    python -m tools.xmodel.run run     --config ... --yes          # 真正调用；超预算就停
    python -m tools.xmodel.run run     --config ... --mock --yes   # 离线演练：假模型，不联网
    python -m tools.xmodel.run reconvert --config ...              # 用已存的输出重新转换（不花钱）
    python -m tools.xmodel.run reconvert --config ... --skin-scale 1   # 改出 64×64（不花钱）
    python -m tools.xmodel.run gallery --config ...                # 重新生成画廊页

API key：环境变量，或仓库根目录 .env 里写 OPENROUTER_API_KEY=...

规矩（预注册的一部分）：
- 每个 (角色, 提示词, 模型, 第几张) 只生成一次。模型给了结果就算数，
  转换失败、被内容审核拒绝也算数，不重抽。
- 只有网络/服务器错误（没拿到结果）才会在下次运行时重试。
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from . import prompts as P
from .convert3d import convert_render_kind, preview

ROOT = Path(__file__).resolve().parents[2]
API = "https://openrouter.ai/api/v1"
CONFIG = ROOT / "prompts/v1/xmodel_render.json"
KEY_NAME = "OPENROUTER_API_KEY"


# ---------------------------------------------------------------- 配置与输入


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def api_key() -> str | None:
    k = os.environ.get(KEY_NAME)
    if k:
        return k.strip()
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(KEY_NAME + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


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
            missing.append(f"{inp[key]}（.png/.jpg/.webp 均可）")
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
    def slug(self) -> str:
        base = f"{self.char}__{self.pid}__{self.model['id'].replace('/', '_').replace(':', '-')}"
        return base if self.rep == 1 else f"{base}__rep{self.rep}"

    @property
    def est(self) -> float:
        return self.model.get("est_usd", 0.1)


def all_jobs(cfg: dict, chars=None, prompts=None, models=None) -> list[Job]:
    jobs = []
    for ch in cfg["characters"]:
        if chars and ch not in chars:
            continue
        for pid in cfg["image_prompts"]:
            if prompts and pid not in prompts:
                continue
            for m in cfg["image_models"]:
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


class Mock:
    """离线演练用的假模型：把示例渲染图（Image 3）随机缩放平移后当作输出，不联网、不花钱。"""

    def __init__(self, cfg: dict, ins: dict):
        key = next(k for pid in cfg["image_prompts"] for k in P.build(pid)[1] if "example" in k)
        self.src = Image.open(ins[key]).convert("RGB")

    def image(self, model, prompt, images, aspect, params):
        time.sleep(0.1)
        s = random.uniform(0.95, 1.0)
        out = Image.new("RGB", self.src.size, "white")
        small = self.src.resize((int(self.src.width * s), int(self.src.height * s)))
        out.paste(small, (random.randint(0, 20),) * 2)
        return out, {"cost": 0.0, "mock": True}


# ---------------------------------------------------------------- 执行


class Ledger:
    """预算账本：已花 = 日志里所有记录的 cost（没有 cost 的按估价计）；正在跑的按估价预留。"""

    def __init__(self, log: Path, budget: float):
        self.log, self.budget, self.lock = log, budget, threading.Lock()
        self.spent, self.reserved = 0.0, 0.0
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                self.spent += json.loads(line).get("charged", 0.0)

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
    """转换出的皮肤用几倍分辨率：1 = 64×64，2 = 128×128（默认取提示词的设定）。
    由配置里的 skin_scale 或命令行 --skin-scale 改；同一张渲染图两种都能转。"""
    return int(cfg.get("skin_scale", P.SCALE.get(pid, 2)))


def skin_model(pid: str) -> str:
    """皮肤体型：classic（手臂 4 像素）或 slim（3 像素），由提示词对应的模板决定。"""
    return P.SKIN_MODEL.get(pid, "classic")


def with_notes(text: str, cfg: dict, char: str) -> str:
    """配置里的 character_notes：为某个角色补一两句必须保留的特征（如"白色贝雷帽"），
    拼在提示词末尾。没写就原样返回。"""
    note = (cfg.get("character_notes") or {}).get(char)
    return f"{text}\n\nCharacter notes (must be kept): {note.strip()}" if note else text


def _save_outputs(
    out: Path, stem: str, raw: Image.Image, k: int = 2, model: str = "classic"
) -> tuple[Image.Image, dict]:
    """保存模型原图、皮肤（*_skin.png）、同机位重新渲染的预览（*_sheet.png）。
    主皮肤是 128×128 时另存一份 64×64（*_skin64.png）：原版 Java 只认 64×64，
    同一张渲染图按 64 的格子重新取色即可，不用再调用模型。"""
    raw.save(out / f"{stem}.png")
    skin, qc = convert_render_kind(raw, k, model)
    skin.save(out / f"{stem}_skin.png")
    preview(skin, model).save(out / f"{stem}_sheet.png")
    if k != 1:
        convert_render_kind(raw, 1, model)[0].save(out / f"{stem}_skin64.png")
    return skin, qc


def run_job(job: Job, client, cfg: dict, ins: dict, out: Path, ledger: Ledger, phase: str) -> str:
    est = job.est
    if not ledger.reserve(est):
        return "budget"
    aspect = cfg.get("aspect_ratio", {}).get("render", "3:2")
    params = job.model.get("params", {})
    t0 = time.time()

    def rec(status, usage=None, qc=None, err=None, http=None):
        return {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "phase": phase,
            "job": job.slug,
            "char": job.char,
            "prompt": job.pid,
            "model": job.model["id"],
            "status": status,
            "http": http,
            "error": err,
            "usage": usage,
            "charged": _charged(usage, est) if usage is not None else 0.0,
            "latency_s": round(time.time() - t0, 1),
            "qc": qc,
        }

    try:
        text, keys = P.build(job.pid)
        text = with_notes(text, cfg, job.char)
        urls = [data_url(ins[f"ref:{job.char}" if k == "ref" else k]) for k in keys]
        raw, usage = client.image(job.model["id"], text, urls, aspect, params)
        if raw is None:
            r = rec("no_output", usage)
        else:
            _, qc = _save_outputs(out, job.slug, raw, skin_scale(cfg, job.pid), skin_model(job.pid))
            r = rec("ok" if qc.get("ok") else "convert_fail", usage, qc)
    except ApiError as e:
        # 内容审核拒绝（版权角色等）是模型的结果，不是故障：记为 refused、标记完成、不重抽
        refused = e.status == 400 and any(
            k in str(e) for k in ("moderation", "PROHIBITED", "content_policy", "safety")
        )
        r = rec("refused" if refused else "api_error", err=str(e)[:600], http=e.status)
    except Exception as e:  # noqa: BLE001
        r = rec("crash", err=repr(e)[:600])

    ledger.settle(est, r)
    # 拿到了模型结果（哪怕转换失败/被拒）就标记完成，以后不重抽；网络错误不标记，下次重试
    if r["status"] not in ("api_error", "crash"):
        (out / f"{job.slug}.done.json").write_text(
            json.dumps({"final": r["status"], "records": [r]}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
    return r["status"]


def _table(rows: list[list[str]]):
    w = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))


def plan(cfg, jobs, out):
    todo = [j for j in jobs if not (out / f"{j.slug}.done.json").exists()]
    by: dict[str, tuple[int, float]] = {}
    for j in todo:
        n, c = by.get(j.model["id"], (0, 0.0))
        by[j.model["id"]] = (n + 1, c + j.est)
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
            "⚠ 估价超过剩余预算：会跑到预算用完为止。可以提高 budget_usd，或用 --chars 缩小范围。"
        )
    return todo, total


def check(cfg, missing) -> int:
    ok = not missing
    print("缺少输入图片：\n  " + "\n  ".join(missing) if missing else "输入图片齐全。")
    key = api_key()
    if not key:
        print(f"\n没找到 {KEY_NAME}（环境变量或仓库根目录 .env）。")
        return 1
    client = OpenRouter(key)
    try:
        known = {m["id"] for m in client.get("/models")["data"]}
        try:
            known |= {m["id"] for m in client.get("/images/models").get("data", [])}
        except Exception:  # noqa: BLE001
            pass
    except Exception as e:  # noqa: BLE001
        print("\n连不上 OpenRouter：", e)
        return 1
    print("\nOpenRouter 上配置的模型：")
    for m in cfg["image_models"]:
        found = m["id"] in known
        ok &= found
        print(f"  {'✓' if found else '✗ 找不到'}  {m['id']}")
    return 0 if ok else 1


def reconvert(out: Path, cfg: dict) -> int:
    n = 0
    for p in sorted(out.glob("*.done.json")):
        slug = p.name[: -len(".done.json")]
        pid = slug.split("__")[1]
        src = out / f"{slug}.png"
        if src.exists() and pid in P.OUTPUT:
            _, qc = _save_outputs(out, slug, Image.open(src), skin_scale(cfg, pid), skin_model(pid))
            (out / f"{slug}.qc.json").write_text(
                json.dumps(qc, ensure_ascii=False), encoding="utf-8"
            )
            n += 1
    print(f"重新转换 {n} 个输出（质检结果写在 *.qc.json，原日志不改）。")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("cmd", choices=["check", "plan", "run", "reconvert", "gallery"])
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--chars", nargs="*")
    ap.add_argument("--prompts", nargs="*")
    ap.add_argument("--models", nargs="*", help="模型 ID 的一部分即可")
    ap.add_argument("--yes", action="store_true", help="确认真正调用（花钱）")
    ap.add_argument("--mock", action="store_true", help="离线演练，不联网")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--max-jobs", type=int, help="本次最多跑几个任务（其余下次接着跑）")
    ap.add_argument(
        "--skin-scale",
        type=int,
        choices=[1, 2],
        help="皮肤分辨率：1 = 64×64，2 = 128×128（默认取配置里的 skin_scale）",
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
    from .gallery import build_gallery

    if a.cmd == "check":
        return check(cfg, missing)
    if a.cmd == "plan":
        plan(cfg, jobs, out)
        return 0
    if a.cmd == "reconvert":
        return reconvert(out, cfg)
    if a.cmd == "gallery":
        print(build_gallery(out, cfg))
        return 0

    if missing:
        print("缺少输入图片：\n  " + "\n  ".join(missing))
        return 1
    todo, _total = plan(cfg, jobs, out)
    if a.max_jobs:
        todo = todo[: a.max_jobs]
        print(f"本次只跑前 {len(todo)} 个。")
    if not todo:
        return 0
    if not a.yes:
        print("\n这是估价。确认要调用就加 --yes 再运行一次。")
        return 0
    if a.mock:
        client = Mock(cfg, ins)
    else:
        key = api_key()
        if not key:
            raise SystemExit(f"没找到 {KEY_NAME}（环境变量或仓库根目录 .env）。")
        client = OpenRouter(key)
    ledger = Ledger(out / "log.jsonl", 1e9 if a.mock else cfg["budget_usd"])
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
    print("画廊：", build_gallery(out, cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
