import argparse
import asyncio
import json
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import chz
import pyarrow.parquet as pq
import sympy as sp
import tinker
from transformers import AutoTokenizer

from tinker_cookbook.rl import train as rl_train
from tinker_cookbook.rl.types import (
    Action,
    Env,
    EnvGroupBuilder,
    Observation,
    RLDataset,
    RLDatasetBuilder,
    StepResult,
)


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
    s = s.strip()
    s = s.replace("\\$", "").replace("$", "").replace(",", "")
    s = re.sub(r"\\(left|right|text|mathrm|mathbf|displaystyle)\b", "", s)
    s = re.sub(r"\\dfrac\b", r"\\frac", s)
    s = re.sub(r"\\tfrac\b", r"\\frac", s)
    s = s.rstrip(".").strip()
    s = re.sub(r"\s+", "", s)
    return s


def _latex_to_sympy_expr(s: str) -> str:
    s = _normalize_math_str(s)
    for _ in range(4):
        new_s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        if new_s == s:
            break
        s = new_s
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("^", "**")
    return s


def grade_math(prediction: str | None, ground_truth: str) -> bool:
    if not prediction:
        return False
    p_norm = _normalize_math_str(prediction)
    g_norm = _normalize_math_str(ground_truth)
    if p_norm == g_norm:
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
        diff = sp.simplify(pe - ge)
        if diff == 0:
            return True
        if abs(complex(pe.evalf()) - complex(ge.evalf())) <= 1e-6:
            return True
    except Exception:
        pass
    return False


def split_think_and_answer(text: str) -> tuple[str | None, str]:
    m = re.search(r"<think>(.*?)</think>(.*)", text, flags=re.DOTALL)
    if m:
        think = m.group(1).strip()
        ans = m.group(2).strip()
        return (think or None), (ans or text)
    if "<think>" in text:
        think = text.split("<think>", 1)[1].strip()
        return (think or None), ""
    return None, text


class TraceWriter:
    def __init__(self, path: str, model_name: str):
        self.path = Path(path)
        self.model_name = model_name
        self._lock = threading.Lock()
        self._counter = 0

    def write_episode(
        self,
        *,
        step_idx: int,
        group_id: str,
        prompt_text: str,
        prompt_tokens: list[int],
        response_text: str,
        action_tokens: list[int],
        ground_truth: str,
        extracted: str | None,
        reward: float,
        has_boxed: bool,
        stop_reason: str | None,
        t_start: float,
        t_end: float,
    ) -> None:
        with self._lock:
            self._counter += 1
            ep_num = self._counter
        think_text, answer_text = split_think_and_answer(response_text)
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": answer_text if answer_text else response_text,
        }
        if think_text:
            assistant_msg["reasoning_content"] = think_text
        is_trunc = stop_reason in ("length", "max_tokens", "max_sampled_tokens")
        record = {
            "id": f"ep-{step_idx:05d}-{ep_num:06d}",
            "ok": True,
            "env": {"id": "dapo-math-17k", "name": "dapo-math-17k"},
            "group": {"id": group_id},
            "num_input_tokens": len(prompt_tokens),
            "num_output_tokens": len(action_tokens),
            "num_turns": 1,
            "is_timeout": False,
            "run": {"type": "rl", "work": {"type": "train"}},
            "traces": [
                {
                    "id": f"tr-{step_idx:05d}-{ep_num:06d}",
                    "agent": {"name": self.model_name},
                    "task": {
                        "data": {
                            "question": prompt_text,
                            "answer": ground_truth,
                            "extracted": extracted if extracted is not None else "(none)",
                        }
                    },
                    "reward": float(reward),
                    "rewards": {"correct": {"score": float(reward)}},
                    "metrics": {
                        "correct": float(reward),
                        "has_boxed": 1.0 if has_boxed else 0.0,
                        "step": float(step_idx),
                    },
                    "is_completed": not is_trunc,
                    "is_truncated": is_trunc,
                    "stop_condition": stop_reason or "stop",
                    "timing": {"start": t_start, "duration": max(0.0, t_end - t_start)},
                    "info": {
                        "kind": "train",
                        "step": step_idx,
                        "effective": True,
                        "dispatch": {"time": t_start},
                        "arrival": {"time": t_end},
                    },
                    "nodes": [
                        {
                            "message": {"role": "user", "content": prompt_text},
                            "token_ids": list(prompt_tokens),
                            "mask": [0] * len(prompt_tokens),
                            "timestamp": t_start,
                        },
                        {
                            "parent": 0,
                            "message": assistant_msg,
                            "token_ids": list(action_tokens),
                            "mask": [1] * len(action_tokens),
                            "timestamp": t_end,
                        },
                    ],
                }
            ],
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)


class DAPOMathEnv(Env):
    def __init__(
        self,
        prompt_text: str,
        prompt_tokens: list[int],
        stop_tokens: list[int],
        ground_truth: str,
        tokenizer,
        trace_writer: TraceWriter,
        step_idx: int,
        group_id: str,
    ):
        self.prompt_text = prompt_text
        self.prompt_tokens = prompt_tokens
        self.stop_tokens = stop_tokens
        self.ground_truth = ground_truth
        self.tokenizer = tokenizer
        self.trace_writer = trace_writer
        self.step_idx = step_idx
        self.group_id = group_id
        self._t_start = time.time()

    async def initial_observation(self) -> tuple[Observation, list[int]]:
        self._t_start = time.time()
        return tinker.ModelInput.from_ints(self.prompt_tokens), self.stop_tokens

    async def step(self, action: Action, **kwargs) -> StepResult:
        t_end = time.time()
        extra = kwargs.get("extra")
        stop_reason = getattr(extra, "stop_reason", None) if extra is not None else None
        text = self.tokenizer.decode(action, skip_special_tokens=True)
        boxed = extract_last_boxed(text)
        has_boxed = boxed is not None
        pred = boxed
        if pred is None:
            m = re.findall(r"(?:Answer|answer|ANSWER)\s*[:：]\s*([^\n]+)", text)
            if m:
                pred = m[-1].strip()
        correct = grade_math(pred, self.ground_truth)
        reward = 1.0 if correct else 0.0
        self.trace_writer.write_episode(
            step_idx=self.step_idx,
            group_id=self.group_id,
            prompt_text=self.prompt_text,
            prompt_tokens=self.prompt_tokens,
            response_text=text,
            action_tokens=list(action),
            ground_truth=self.ground_truth,
            extracted=pred,
            reward=reward,
            has_boxed=has_boxed,
            stop_reason=stop_reason,
            t_start=self._t_start,
            t_end=t_end,
        )
        return StepResult(
            reward=reward,
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=self.stop_tokens,
            metrics={
                "correct": reward,
                "has_boxed": 1.0 if has_boxed else 0.0,
            },
        )


class DAPOMathGroupBuilder(EnvGroupBuilder):
    def __init__(
        self,
        prompt_text: str,
        prompt_tokens: list[int],
        stop_tokens: list[int],
        ground_truth: str,
        group_size: int,
        tokenizer,
        trace_writer: TraceWriter,
        step_idx: int,
        group_id: str,
    ):
        self.prompt_text = prompt_text
        self.prompt_tokens = prompt_tokens
        self.stop_tokens = stop_tokens
        self.ground_truth = ground_truth
        self.group_size = group_size
        self.tokenizer = tokenizer
        self.trace_writer = trace_writer
        self.step_idx = step_idx
        self.group_id = group_id

    async def make_envs(self) -> Sequence[Env]:
        return [
            DAPOMathEnv(
                self.prompt_text,
                self.prompt_tokens,
                self.stop_tokens,
                self.ground_truth,
                self.tokenizer,
                self.trace_writer,
                self.step_idx,
                self.group_id,
            )
            for _ in range(self.group_size)
        ]

    def logging_tags(self) -> list[str]:
        return ["dapo_math_17k"]


def load_dapo_math_problems(parquet_path: str, seed: int) -> list[tuple[str, str]]:
    table = pq.read_table(parquet_path)
    rows = table.to_pylist()
    seen: set[str] = set()
    problems: list[tuple[str, str]] = []
    for row in rows:
        prompt_field = row.get("prompt")
        if isinstance(prompt_field, list) and prompt_field:
            content = str(prompt_field[-1].get("content", "")).strip()
        elif isinstance(prompt_field, str):
            content = prompt_field.strip()
        else:
            continue
        rm = row.get("reward_model") or {}
        gt = str(rm.get("ground_truth", "")).strip()
        if not content or not gt:
            continue
        if "boxed" not in content.lower():
            content = content + "\n\nPut your final answer inside \\boxed{}."
        if content in seen:
            continue
        seen.add(content)
        problems.append((content, gt))
    rng = random.Random(seed)
    rng.shuffle(problems)
    return problems


class DAPOMathDataset(RLDataset):
    def __init__(
        self,
        tokenizer,
        parquet_path: str,
        trace_writer: TraceWriter,
        groups_per_batch: int,
        group_size: int,
        num_batches: int,
        seed: int,
    ):
        self.tokenizer = tokenizer
        self.trace_writer = trace_writer
        self.groups_per_batch = groups_per_batch
        self.group_size = group_size
        self.num_batches = num_batches
        self.problems = load_dapo_math_problems(parquet_path, seed)
        print(f"Loaded {len(self.problems)} unique DAPO-Math-17k problems (seed={seed})", flush=True)
        stop_ids = []
        for tok in ("<|im_end|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0:
                stop_ids.append(tid)
        if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in stop_ids:
            stop_ids.append(tokenizer.eos_token_id)
        self.stop_tokens = stop_ids

    def __len__(self) -> int:
        return self.num_batches

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        start = (index * self.groups_per_batch) % len(self.problems)
        builders = []
        for i in range(self.groups_per_batch):
            q, gt = self.problems[(start + i) % len(self.problems)]
            msgs = [{"role": "user", "content": q}]
            try:
                toks = self.tokenizer.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=True, enable_thinking=True
                )
            except TypeError:
                toks = self.tokenizer.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=True
                )
            ids = list(toks["input_ids"]) if hasattr(toks, "get") else list(toks)
            if len(ids) > 1536:
                ids = ids[-1536:]
            builders.append(
                DAPOMathGroupBuilder(
                    prompt_text=q,
                    prompt_tokens=ids,
                    stop_tokens=self.stop_tokens,
                    ground_truth=gt,
                    group_size=self.group_size,
                    tokenizer=self.tokenizer,
                    trace_writer=self.trace_writer,
                    step_idx=index,
                    group_id=f"s{index:04d}-g{i:02d}",
                )
            )
        return builders


@chz.chz
class DAPOMathDatasetBuilder(RLDatasetBuilder):
    model_path: str
    parquet_path: str
    traces_path: str
    model_name: str
    groups_per_batch: int = 16
    group_size: int = 8
    num_batches: int = 400
    seed: int = 42

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        tok = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        tw = TraceWriter(self.traces_path, self.model_name)
        return (
            DAPOMathDataset(
                tok,
                self.parquet_path,
                tw,
                self.groups_per_batch,
                self.group_size,
                self.num_batches,
                self.seed,
            ),
            None,
        )


def main():
    p = argparse.ArgumentParser(description="Run DAPO-Math-17k RL against a Tinker / Miles server with full Traces & metrics.")
    p.add_argument("--base-url", required=True, help="Tinker / Miles server URL (e.g. http://127.0.0.1:26941).")
    p.add_argument("--model-name", default="Qwen/Qwen3-4B", help="Logical model identifier recorded in config/fingerprint.")
    p.add_argument("--model-path", required=True, help="Local HF model/tokenizer path.")
    p.add_argument("--parquet-path", required=True, help="Path to dapo-math-17k.parquet.")
    p.add_argument("--log-path", required=True, help="Run output directory for metrics.jsonl, traces.jsonl, config.json.")
    p.add_argument("--recipe-name", default="dapo_math_17k_rl", help="Recipe name recorded in config.json.")
    p.add_argument("--lora-rank", type=int, default=0, help="LoRA rank (0 = Full-FT).")
    p.add_argument("--loss-fn", default="ppo", help="RL loss function (ppo, cispo, dro, importance_sampling).")
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--groups-per-batch", type=int, default=16)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--num-substeps", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--compute-post-kl-every", type=int, default=0, help="Compute pre/post step KL every N steps (0=off).")
    p.add_argument("--kl-base-monitor-every", type=int, default=0, help="Monitor-only KL vs base model every N steps (0=off).")
    p.add_argument("--remove-constant-reward-groups", action="store_true", help="Drop all-good / all-bad groups.")
    p.add_argument("--no-deterministic", action="store_true", help="Disable deterministic rollout/training mode.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.log_path, exist_ok=True)
    os.environ.setdefault("TINKER_API_KEY", "tml-local-rl")

    cfg = rl_train.Config(
        learning_rate=args.lr,
        grad_clip_norm=args.grad_clip_norm,
        dataset_builder=DAPOMathDatasetBuilder(
            model_path=args.model_path,
            parquet_path=args.parquet_path,
            traces_path=os.path.join(args.log_path, "traces.jsonl"),
            model_name=args.model_name,
            groups_per_batch=args.groups_per_batch,
            group_size=args.group_size,
            num_batches=args.max_steps,
            seed=args.seed,
        ),
        model_name=args.model_name,
        tokenizer_path=args.model_path,
        recipe_name=args.recipe_name,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        lora_rank=args.lora_rank,
        loss_fn=args.loss_fn,
        num_substeps=args.num_substeps,
        base_url=args.base_url,
        log_path=args.log_path,
        save_every=args.save_every,
        eval_every=0,
        max_steps=args.max_steps,
        compute_post_kl_every=args.compute_post_kl_every,
        kl_base_monitor_every=args.kl_base_monitor_every,
        remove_constant_reward_groups=args.remove_constant_reward_groups,
        seed=args.seed,
        deterministic=not args.no_deterministic,
        save_run_fingerprint=True,
    )
    asyncio.run(rl_train.main(cfg))


if __name__ == "__main__":
    main()
