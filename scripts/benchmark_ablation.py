"""Ablation benchmark for the multi-agent fact-check pipeline (A2A agents).

Knowledge base: ViFactCheck article contexts (all splits) chunked into passages
and indexed with BM25 (self-built RAG, replaces web search). Claims: random
ViFactCheck *test* statements labelled Supported (REAL) / Refuted (FAKE) that
have a locally crawled image (NEI is dropped).

2x2 ablation: debate on/off  x  evaluator agent (COOLANT [+PhoBERT]) on/off.
Agents run in-process (same functions the A2A services wrap, no HTTP hop).

  debate on : advocates debate -> judge (fused score is authoritative) -> expert
  debate off: expert LLM decides alone from RAG evidence (+ model signals)

Usage:
  .venv/bin/python scripts/benchmark_ablation.py --n 150 --workers 4
  .venv/bin/python scripts/benchmark_ablation.py --resume logs/benchmark/<run> [--n 300]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
# RAG has a single (trusted) evidence pool, so the real-vs-fake evidence-count
# signal in the judge's fusion is meaningless and would bias towards REAL.
os.environ.setdefault("FACTCHECK_JUDGE_EVIDENCE_WEIGHT", "0")

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)

ARMS = [  # (name, debate, evaluator)
    ("no-debate / no-evaluator", False, False),
    ("no-debate / +evaluator", False, True),
    ("+debate / no-evaluator", True, False),
    ("+debate / +evaluator", True, True),
]
GOLD = {"0": "REAL", "1": "FAKE"}  # ViFactCheck: 0 Supported, 1 Refuted, 2 NEI


# ── data ────────────────────────────────────────────────────────────────────
def load_vifactcheck():
    from datasets import load_dataset

    return load_dataset("tranthaihoa/vifactcheck")


def sample_claims(ds, n: int, seed: int) -> list[dict]:
    data_crawl = Path(os.environ.get("DATA_CRAWLED", ROOT / "data_crawl")) / "data"
    imgs = {}
    for p in (data_crawl / "json").glob("news_data_vifactcheck_test_labeled.json"):
        for a in json.load(open(p)):
            for im in a["media"]["images"]:
                f = data_crawl / im["path"]
                if f.exists():
                    imgs[a["metadata"]["source_url"]] = str(f)
                    break
    pool = [
        {
            "id": str(r["index"]),
            "statement": r["Statement"],
            "gold": GOLD[str(r["labels"])],
            "url": r["Url"],
            "image": imgs[r["Url"]],
        }
        for r in ds["test"]
        if str(r["labels"]) in GOLD and r["Url"] in imgs
    ]
    random.Random(seed).shuffle(pool)
    return pool[:n]


# ── RAG ─────────────────────────────────────────────────────────────────────
def _tok(text: str) -> list[str]:
    w = re.findall(r"\w+", text.lower())
    return w + [f"{a}_{b}" for a, b in zip(w, w[1:])]


class RAG:
    def __init__(self, ds, window: int = 4, stride: int = 2):
        from rank_bm25 import BM25Okapi

        self.passages: list[dict] = []
        seen = set()
        for split in ds:
            for r in ds[split]:
                if r["Url"] in seen or not r["Context"]:
                    continue
                seen.add(r["Url"])
                sents = [s for s in re.split(r"(?<=[.!?])\s+", r["Context"]) if s.strip()]
                for i in range(0, max(1, len(sents) - window + stride), stride):
                    self.passages.append(
                        {"url": r["Url"], "title": r["Topic"], "text": " ".join(sents[i : i + window])}
                    )
        self.bm25 = BM25Okapi([_tok(p["text"]) for p in self.passages])

    def retrieve(self, claim: str, k: int, exclude_url: str | None = None) -> list[dict]:
        scores = self.bm25.get_scores(_tok(claim))
        out = []
        for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
            p = self.passages[i]
            if exclude_url and p["url"] == exclude_url:
                continue
            out.append(
                {
                    "title": p["title"],
                    "url": p["url"],
                    "snippet": p["text"],
                    "content": p["text"],
                    "source": "vifactcheck_rag",
                    "score": float(scores[i]),
                    "source_tier": "trusted",
                }
            )
            if len(out) == k:
                break
        return out


# ── pipeline ────────────────────────────────────────────────────────────────
def _merge(state: dict, diff: dict) -> None:
    state.update({k: v for k, v in diff.items() if k != "messages"})


def _patch_debate_inprocess():
    import factcheck_agents.graph as g
    from factcheck_agents.agents.fake_advocate import fake_advocate
    from factcheck_agents.agents.real_advocate import real_advocate

    g.real_advocate, g.fake_advocate = real_advocate, fake_advocate
    return g.debate_node


STANCE_PROMPT = (
    "Bạn là bộ phân loại lập trường. Với CLAIM và danh sách ĐOẠN VĂN, gán nhãn từng đoạn CHỈ dựa trên nội dung đoạn, "
    "không dùng kiến thức ngoài:\n"
    '- "support": đoạn nêu hoặc hàm ý trực tiếp rằng claim đúng.\n'
    '- "refute": đoạn chứa thông tin mâu thuẫn với claim (khác số liệu, tên, thời gian, kết quả sự việc...).\n'
    '- "irrelevant": không đủ liên quan để ủng hộ hay phản bác.\n'
    'Trả về DUY NHẤT JSON: {"stances": ["support|refute|irrelevant", ...]} đúng thứ tự và số lượng đoạn.'
)


def split_by_stance(claim: str, ev: list[dict]) -> tuple[list[dict], list[dict]]:
    """One LLM call tags each retrieved passage; support -> evidence_real, refute -> evidence_fake."""
    from factcheck_agents.agents.llm import get_llm, parse_json

    user = f"CLAIM: {claim}\n\n" + "\n".join(f"[{i + 1}] {e['snippet']}" for i, e in enumerate(ev))
    try:
        data = parse_json(get_llm().invoke([("system", STANCE_PROMPT), ("user", user)]).content) or {}
        st = [str(x).lower() for x in data.get("stances", [])]
    except Exception:
        st = []
    if len(st) != len(ev):
        return ev, []  # fall back to the single-pool layout
    real = [e for e, x in zip(ev, st) if x == "support"]
    fake = [dict(e, source_tier="flagged") for e, x in zip(ev, st) if x == "refute"]
    return real, fake


def prepare_claim(c: dict, rag: RAG, k: int, exclude_gold: bool, use_phobert: bool, stance: bool = False) -> dict:
    from factcheck_agents.agents.verify_agent import verify_agent
    from factcheck_agents.graph import initial_state

    ev = rag.retrieve(c["statement"], k, c["url"] if exclude_gold else None)
    base = initial_state(c["statement"], image_path=c["image"], language="vi")
    real, fake = split_by_stance(c["statement"], ev) if stance else (ev, [])
    base.update(evidence=ev, evidence_real=real, evidence_fake=fake, use_evidence=True)
    t0 = time.time()
    out = verify_agent({**base, "use_coolant": True, "use_phobert": use_phobert})
    return {"base": base, "models": out["model_results"], "eval_s": time.time() - t0}


def run_arm(prep: dict, debate: bool, evaluator: bool, debate_node, use_phobert: bool) -> dict:
    import uuid

    from factcheck_agents.agents.expert_agent import expert_agent
    from factcheck_agents.agents.judge_agent import judge_agent

    state = dict(prep["base"], request_id=str(uuid.uuid4()))
    state["use_coolant"], state["use_phobert"] = evaluator, evaluator and use_phobert
    state["model_results"] = prep["models"] if evaluator else []
    t0 = time.time()
    n_turns = 0
    if debate:
        _merge(state, debate_node(state))
        n_turns = len(state.get("debate_turns") or [])
        _merge(state, judge_agent(state))
    _merge(state, expert_agent(state))
    v = state.get("verdict") or {}
    return {
        "pred": v.get("verdict_binary") or "NEI",
        "confidence": v.get("confidence"),
        "debate_turns": n_turns,
        "debate_exit": state.get("debate_exit_reason"),
        "elapsed_s": round(time.time() - t0 + (prep["eval_s"] if evaluator else 0), 2),
        "no_verdict": not v,
    }


# ── metrics / report ────────────────────────────────────────────────────────
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def f1(rows: list[dict], cls: str) -> float:
    tp = sum(r["pred"] == cls and r["gold"] == cls for r in rows)
    fp = sum(r["pred"] == cls and r["gold"] != cls for r in rows)
    fn = sum(r["pred"] != cls and r["gold"] == cls for r in rows)
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def report(rows: list[dict], meta: dict) -> str:
    lines = [
        f"## A2A ablation benchmark ({meta['n']} claims, ViFactCheck test, REAL/FAKE only, seed={meta['seed']})",
        "",
        f"RAG: BM25 over ViFactCheck contexts, top-{meta['k']}"
        + (", gold article excluded" if meta["exclude_gold"] else ", gold article included")
        + (", LLM stance split (support/refute)" if meta.get("stance") else "")
        + f"; LLM: {meta['llm']}; evaluator: COOLANT" + (" + PhoBERT" if meta["phobert"] else "") + ".",
        "",
        "| Config | Debate | Evaluator | Acc | 95% CI | Macro-F1 | F1 REAL | F1 FAKE | NEI/err % | Avg s/claim |",
        "|---|:-:|:-:|--:|:-:|--:|--:|--:|--:|--:|",
    ]
    for name, d, e in ARMS:
        rs = [r for r in rows if r["arm"] == name]
        if not rs:
            continue
        n = len(rs)
        ok = sum(r["pred"] == r["gold"] for r in rs)
        lo, hi = wilson(ok, n)
        fr, ff = f1(rs, "REAL"), f1(rs, "FAKE")
        nei = sum(r["pred"] not in ("REAL", "FAKE") for r in rs)
        lines.append(
            f"| {name} | {'yes' if d else 'no'} | {'yes' if e else 'no'} | {ok / n:.1%} | "
            f"{lo:.1%}-{hi:.1%} | {(fr + ff) / 2:.3f} | {fr:.3f} | {ff:.3f} | "
            f"{nei / n:.1%} | {sum(r['elapsed_s'] for r in rs) / n:.1f} |"
        )
    lines += ["", "NEI/err = predicted NEI or no verdict; counted as wrong in Acc and as a miss in F1."]
    return "\n".join(lines)


# ── main ────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="claims (default 150; on --resume, extends the run)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=5, help="retrieved passages per claim")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--exclude-gold", action="store_true", help="hide the claim's own article from RAG (harder)")
    ap.add_argument("--stance", action="store_true", help="LLM tags each retrieved passage support/refute -> evidence_real/evidence_fake")
    ap.add_argument("--debate-only", action="store_true", help="run only the two +debate arms")
    ap.add_argument("--phobert", action="store_true", help="also use PhoBERT in the evaluator agent")
    ap.add_argument("--resume", type=str, default=None, help="run dir to resume / re-report")
    a = ap.parse_args()

    from factcheck_agents.config import settings

    if a.stance:  # evidence now has two sides, so the judge's real-vs-fake evidence signal is meaningful
        os.environ.pop("FACTCHECK_JUDGE_EVIDENCE_WEIGHT", None)
    if not settings.has_llm():
        sys.exit("OPENAI_API_KEY missing")

    from factcheck_agents.agents.llm import get_llm

    try:
        get_llm().invoke([("user", "ping")])
    except Exception as exc:
        sys.exit(f"LLM {settings.llm_model} unusable: {str(exc)[:200]}")

    run_dir = Path(a.resume) if a.resume else ROOT / "logs" / "benchmark" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    from langchain_core.callbacks import BaseCallbackHandler

    usage_lock = threading.Lock()
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    class _Usage(BaseCallbackHandler):
        def on_llm_end(self, response, **kw):
            u = getattr(response.generations[0][0].message, "usage_metadata", None) or {}
            with usage_lock:
                usage["calls"] += 1
                usage["input_tokens"] += u.get("input_tokens", 0)
                usage["output_tokens"] += u.get("output_tokens", 0)

    get_llm().callbacks = [_Usage()]
    res_path = run_dir / "results.jsonl"
    meta = {"n": a.n or 150, "seed": a.seed, "k": a.k, "exclude_gold": a.exclude_gold, "phobert": a.phobert, "stance": a.stance, "llm": settings.llm_model}
    if (run_dir / "meta.json").exists():
        meta = json.load(open(run_dir / "meta.json"))
        meta["n"] = a.n or meta["n"]
        json.dump(meta, open(run_dir / "meta.json", "w"), indent=1)
    else:
        json.dump(meta, open(run_dir / "meta.json", "w"), indent=1)

    rows = [json.loads(l) for l in open(res_path)] if res_path.exists() else []
    done = {(r["id"], r["arm"]) for r in rows}

    ds = load_vifactcheck()
    claims = sample_claims(ds, meta["n"], meta["seed"])
    print(f"{len(claims)} claims; building RAG...", flush=True)
    rag = RAG(ds)
    print(f"RAG: {len(rag.passages)} passages", flush=True)
    from factcheck_agents.agents.verify_agent import _coolant

    _coolant().load()  # load + first predict in the main thread; concurrent lazy loads can segfault
    _coolant().predict(claims[0]["statement"], claims[0]["image"])
    debate_node = _patch_debate_inprocess()
    lock = threading.Lock()

    def work(c: dict) -> None:
        todo = [(n, d, e) for n, d, e in ARMS if (c["id"], n) not in done and (d or not a.debate_only)]
        if not todo:
            return
        try:
            prep = prepare_claim(c, rag, meta["k"], meta["exclude_gold"], meta["phobert"], meta.get("stance", False))
        except Exception as exc:
            print(f"[{c['id']}] prepare failed: {exc}", flush=True)
            return
        for name, d, e in todo:
            try:
                r = run_arm(prep, d, e, debate_node, meta["phobert"])
            except Exception as exc:
                r = {"pred": "ERROR", "error": str(exc)[:200], "elapsed_s": 0.0}
            r.update(id=c["id"], arm=name, gold=c["gold"])
            with lock:
                rows.append(r)
                with open(res_path, "a") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                print(f"[{len(rows)}/{len(claims) * len(ARMS)}] {c['id']} {name}: {r['pred']} (gold {c['gold']})", flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, claims))

    up = run_dir / "usage.json"
    if up.exists():  # accumulate across resumes
        prev = json.load(open(up))
        usage = {k: usage[k] + prev.get(k, 0) for k in usage}
    json.dump(usage, open(up, "w"), indent=1)
    print(f"LLM usage (this + earlier tracked sessions): {usage}")
    md = report(rows, meta)
    (run_dir / "report.md").write_text(md + "\n")
    print("\n" + md)


if __name__ == "__main__":
    main()
