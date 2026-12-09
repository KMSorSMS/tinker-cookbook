import argparse
import asyncio
import json
import os
import random
import re
import time
from collections import defaultdict

import aiohttp
import pyarrow.parquet as pq
import sympy as sp
from transformers import AutoTokenizer


def extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        idx = text.rfind("\\fbox{")
        if idx == -1:
            return None
        start = idx + len("\\fbox{")
    else:
        start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return text[start : i - 1].strip()
    return None


def _normalize_math_str(s: str) -> str:
    s = str(s).strip()
    s = s.replace("\\$", "").replace("$", "").replace(",", "")
    s = re.sub(r"\\(left|right|displaystyle|mathrm|mathbf|textbf|text)\b", "", s)
    s = re.sub(r"\\dfrac\b", r"\\frac", s)
    s = re.sub(r"\\tfrac\b", r"\\frac", s)
    s = re.sub(r"\^\{?\\circ\}?", "", s)
    s = s.replace("\\%", "").replace("%", "")
    # unwrap trivial braces like {42} -> 42 when alone
    if s.startswith("{") and s.endswith("}") and "{" not in s[1:-1]:
        s = s[1:-1]
    s = s.rstrip(".").strip()
    s = re.sub(r"\s+", "", s)
    return s


def _latex_to_sympy_expr(s: str) -> str:
    s = _normalize_math_str(s)
    # implicit \frac12 style -> \frac{1}{2}
    s = re.sub(r"\\frac([0-9a-zA-Z])([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    for _ in range(6):
        new_s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        new_s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", new_s)
        if new_s == s:
            break
        s = new_s
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("^", "**")
    # Insert * between digit and letter/paren, e.g. 2pi -> 2*pi, 3sqrt -> 3*sqrt
    s = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", s)
    s = re.sub(r"(\))(\d|[a-zA-Z(])", r"\1*\2", s)
    return s


def grade_math(prediction: str | None, ground_truth: str) -> bool:
    if not prediction:
        return False
    p_norm = _normalize_math_str(prediction)
    g_norm = _normalize_math_str(ground_truth)
    if p_norm == g_norm:
        return True
    if p_norm.lower() == g_norm.lower():
        return True
    try:
        pf = float(p_norm)
        gf = float(g_norm)
        if abs(pf - gf) <= 1e-6 * max(1.0, abs(gf)):
            return True
    except Exception:
        pass
    try:
        pe = sp.sympify(_latex_to_sympy_expr(prediction))
        ge = sp.sympify(_latex_to_sympy_expr(ground_truth))
        if isinstance(pe, (tuple, list, sp.Tuple)) or isinstance(ge, (tuple, list, sp.Tuple)):
            return list(pe) == list(ge)
        diff = sp.simplify(pe - ge)
        if diff == 0:
            return True
        if abs(complex(pe.evalf()) - complex(ge.evalf())) <= 1e-6:
            return True
    except Exception:
        pass
    return False


def format_prompt(q: str) -> str:
    q = q.strip()
    if "boxed" not in q.lower():
        q = q + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
    return q


def load_benchmarks(eval_dir: str, dapo_parquet: str | None = None):
    base = eval_dir
    tasks = []

    # 1. AIME 2024 (30 x 4 samples)
    a24 = pq.read_table(f"{base}/aime24/data/train-00000-of-00001.parquet").to_pylist()
    for idx, row in enumerate(a24):
        tasks.append({
            "bench": "AIME2024",
            "id": str(row.get("id", idx)),
            "problem": format_prompt(row["problem"]),
            "answer": str(row["answer"]).strip(),
            "n_samples": 4,
            "meta": {"year": row.get("year")},
        })

    # 2. AIME 2025 (30 x 4 samples)
    with open(f"{base}/aime25/test.jsonl") as f:
        a25 = [json.loads(l) for l in f if l.strip()]
    for idx, row in enumerate(a25):
        tasks.append({
            "bench": "AIME2025",
            "id": str(row.get("id", idx)),
            "problem": format_prompt(row["problem"]),
            "answer": str(row["answer"]).strip(),
            "n_samples": 4,
            "meta": {},
        })

    # 3. MATH-500 (500 x 1 sample)
    with open(f"{base}/math500/test.jsonl") as f:
        m500 = [json.loads(l) for l in f if l.strip()]
    for idx, row in enumerate(m500):
        tasks.append({
            "bench": "MATH500",
            "id": str(row.get("unique_id", idx)),
            "problem": format_prompt(row["problem"]),
            "answer": str(row["answer"]).strip(),
            "n_samples": 1,
            "meta": {"level": row.get("level"), "subject": row.get("subject")},
        })

    # 4. DAPO-Math Held-out 200 (zero overlap with early training steps under seed=42)
    if not dapo_parquet:
        return tasks
    rows = pq.read_table(dapo_parquet).to_pylist()
    seen = set()
    problems = []
    for row in rows:
        pf = row.get("prompt")
        content = str(pf[-1].get("content", "")).strip() if isinstance(pf, list) and pf else (str(pf).strip() if isinstance(pf, str) else "")
        gt = str((row.get("reward_model") or {}).get("ground_truth", "")).strip()
        if not content or not gt:
            continue
        if "boxed" not in content.lower():
            content = content + "\n\nPut your final answer inside \\boxed{}."
        if content in seen:
            continue
        seen.add(content)
        problems.append((content, gt))
    random.Random(42).shuffle(problems)
    # Training steps 0..185 consumed indices [0 .. 2976)
    for idx, (q, gt) in enumerate(problems[10000:10200]):
        tasks.append({
            "bench": "DAPO_HELDOUT200",
            "id": f"dapo-{10000+idx}",
            "problem": q,
            "answer": gt,
            "n_samples": 1,
            "meta": {},
        })
    return tasks


async def run_one(session, sem, url, job, args):
    async with sem:
        max_new = min(args.max_tokens, args.ctx_len - len(job["input_ids"]) - 16)
        payload = {
            "input_ids": job["input_ids"],
            "sampling_params": {
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "max_new_tokens": max_new,
                "stop_token_ids": [151645, 151643],
                "sampling_seed": job["seed"],
            },
        }
        for attempt in range(4):
            try:
                async with session.post(f"{url}/generate", json=payload, timeout=aiohttp.ClientTimeout(total=600)) as resp:
                    if resp.status != 200:
                        txt = await resp.text()
                        raise RuntimeError(f"HTTP {resp.status}: {txt[:200]}")
                    out = await resp.json()
                    text = out.get("text", "")
                    meta_info = out.get("meta_info", {})
                    fin = meta_info.get("finish_reason", {})
                    fin_type = fin.get("type") if isinstance(fin, dict) else str(fin)
                    comp_toks = int(meta_info.get("completion_tokens", 0))
                    boxed = extract_last_boxed(text)
                    correct = grade_math(boxed, job["answer"])
                    return {
                        "bench": job["bench"],
                        "id": job["id"],
                        "sample_idx": job["sample_idx"],
                        "seed": job["seed"],
                        "answer": job["answer"],
                        "pred": boxed,
                        "correct": correct,
                        "finish_reason": fin_type,
                        "truncated": (fin_type == "length"),
                        "completion_tokens": comp_toks,
                        "meta": job["meta"],
                        "text_tail": text[-400:],
                    }
            except Exception as e:
                if attempt == 3:
                    return {
                        "bench": job["bench"],
                        "id": job["id"],
                        "sample_idx": job["sample_idx"],
                        "seed": job["seed"],
                        "answer": job["answer"],
                        "pred": None,
                        "correct": False,
                        "finish_reason": f"error:{e}",
                        "truncated": False,
                        "completion_tokens": 0,
                        "meta": job["meta"],
                        "text_tail": "",
                    }
                await asyncio.sleep(2 * (attempt + 1))


async def main_async(args):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tasks = load_benchmarks(args.eval_dir, args.dapo_parquet)
    jobs = []
    for t in tasks:
        try:
            enc = tok.apply_chat_template([{"role": "user", "content": t["problem"]}], tokenize=True, add_generation_prompt=True, enable_thinking=True)
        except TypeError:
            enc = tok.apply_chat_template([{"role": "user", "content": t["problem"]}], tokenize=True, add_generation_prompt=True)
        ids = list(enc["input_ids"]) if hasattr(enc, "get") else list(enc)
        for k in range(t["n_samples"]):
            jobs.append({
                "bench": t["bench"],
                "id": t["id"],
                "sample_idx": k,
                "seed": 1234 + k,
                "input_ids": ids,
                "answer": t["answer"],
                "meta": t["meta"],
            })

    print(f"[{args.label}] Loaded {len(tasks)} problems -> {len(jobs)} rollout jobs, concurrency={args.concurrency}, max_tokens={args.max_tokens}", flush=True)
    sem = asyncio.Semaphore(args.concurrency)
    conn = aiohttp.TCPConnector(limit=args.concurrency + 32)
    results = []
    done = 0
    async with aiohttp.ClientSession(connector=conn) as session:
        coros = [run_one(session, sem, args.url, j, args) for j in jobs]
        with open(args.out, "w") as fout:
            for fut in asyncio.as_completed(coros):
                r = await fut
                results.append(r)
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                done += 1
                if done % 100 == 0 or done == len(jobs):
                    fout.flush()
                    el = time.time() - t0
                    acc = sum(1 for x in results if x["correct"]) / len(results)
                    tr = sum(1 for x in results if x["truncated"]) / len(results)
                    print(f"[{args.label}] {done}/{len(jobs)} ({el:.0f}s) running_acc={acc:.3f} running_trunc={tr:.3f}", flush=True)

    # Summary
    by_bench = defaultdict(list)
    for r in results:
        by_bench[r["bench"]].append(r)
    summary = {"label": args.label, "elapsed_s": round(time.time() - t0, 1), "benchmarks": {}}
    for b in ["AIME2024", "AIME2025", "MATH500", "DAPO_HELDOUT200"]:
        rs = by_bench[b]
        if not rs:
            continue
        by_id = defaultdict(list)
        for r in rs:
            by_id[r["id"]].append(r)
        avg_acc = sum(1 for r in rs if r["correct"]) / len(rs)
        pass_k = sum(1 for grp in by_id.values() if any(r["correct"] for r in grp)) / len(by_id)
        trunc = sum(1 for r in rs if r["truncated"]) / len(rs)
        boxed = sum(1 for r in rs if r["pred"] is not None) / len(rs)
        avg_tok = sum(r["completion_tokens"] for r in rs) / len(rs)
        corr_toks = [r["completion_tokens"] for r in rs if r["correct"]]
        wrong_toks = [r["completion_tokens"] for r in rs if not r["correct"]]
        entry = {
            "problems": len(by_id),
            "samples": len(rs),
            "avg_acc": round(avg_acc, 4),
            "pass_k": round(pass_k, 4),
            "trunc_rate": round(trunc, 4),
            "boxed_rate": round(boxed, 4),
            "avg_tokens": round(avg_tok, 1),
            "avg_correct_tokens": round(sum(corr_toks)/len(corr_toks), 1) if corr_toks else None,
            "avg_wrong_tokens": round(sum(wrong_toks)/len(wrong_toks), 1) if wrong_toks else None,
        }
        if b == "MATH500":
            lv = {}
            for level in sorted({str(r["meta"].get("level")) for r in rs}):
                lrs = [r for r in rs if str(r["meta"].get("level")) == level]
                lv[level] = round(sum(1 for r in lrs if r["correct"]) / len(lrs), 4)
            entry["by_level"] = lv
        summary["benchmarks"][b] = entry
    with open(args.out + ".summary.json", "w") as sf:
        json.dump(summary, sf, indent=2, ensure_ascii=False)
    print("=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--model-path", required=True, help="Local HF tokenizer/model path.")
    p.add_argument("--eval-dir", required=True, help="Directory with aime24/, aime25/, math500/ benchmarks.")
    p.add_argument("--dapo-parquet", default=None, help="Optional dapo-math-17k.parquet for DAPO_HELDOUT200.")
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--ctx-len", type=int, default=6144)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=80)
    args = p.parse_args()
    asyncio.run(main_async(args))
