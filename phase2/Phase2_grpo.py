"""
phase2_grpo.py
===============
Self-Improving RL System — Phase 2: GRPO Training Round

Provides run_grpo_round(), the function Phase 3's IterationController calls
once per RSI iteration. Everything else in this file exists to support it.

Sections:
  § 1  SEED PROGRAMS        — correct code + tests, the raw material
  § 2  MUTATIONS            — bug-injection rules, tagged by difficulty
  § 3  TASK BANK BUILDER    — generates + VALIDATES synthetic bug_fix tasks
  § 4  TASK SAMPLER         — draws a batch honouring curriculum weights
  § 5  REWARD FUNCTION      — wraps the shared verifier for TRL
  § 6  GRPO ROUND           — run_grpo_round(): the Phase 3 entrypoint

CRITICAL DESIGN CONSTRAINT
--------------------------
The verifier is imported from phase3.frozen_eval_runner, NOT redefined here.
Training reward and frozen-eval reward must be computed by identical code —
if they drift apart, you are optimising one metric and measuring another,
and every drift signal in Phase 3 becomes meaningless.

Usage (Colab, wired to Phase 3):
    from phase2.Phase2_grpo import (
        make_grpo_round_fn, make_generate_fix_fn, make_load_checkpoint_fn,
    )
    from phase3.iteration_controller import IterationController

    run_round = make_grpo_round_fn(model=model, tokenizer=tokenizer,
                                   base_dir=PROJECT_DIR)

    controller = IterationController(
        base_dir=PROJECT_DIR,
        generate_fix_fn=make_generate_fix_fn(model, tokenizer),
        run_rl_round_fn=run_round,
        load_checkpoint_fn=make_load_checkpoint_fn(model),
        max_rounds=20,
    )
    controller.run()

Standalone test (no GPU — exercises §1–§5 only):
    python3 -m phase2.Phase2_grpo
"""

import json
import os
import random
import re
import statistics
import subprocess
import tempfile
from typing import Callable, Optional

# Shared verifier — single source of truth for reward computation.
from phase3.frozen_eval_runner import _verify, _extract_code


# ============================================================
# Adapter checkpoint load (shared by GRPO round + controller rollback)
# ============================================================

def load_lora_checkpoint(model, checkpoint_path: str, verbose: bool = True) -> None:
    """
    Load LoRA adapter weights from disk into the live PEFT model in-place.

    Used at the start of each GRPO round (honour checkpoint_path from the
    controller) and on ROLLBACK so generate_fix / the next round share the
    restored best adapter. Does not replace the model object — closures that
    captured `model` keep working.
    """
    if not checkpoint_path:
        return
    if not os.path.isdir(checkpoint_path):
        raise FileNotFoundError(
            f"LoRA checkpoint not found: {checkpoint_path}"
        )

    from peft import set_peft_model_state_dict
    from peft.utils import load_peft_weights

    weights = load_peft_weights(checkpoint_path)
    set_peft_model_state_dict(model, weights)
    if verbose:
        print(f"  [GRPO] Loaded LoRA weights from {checkpoint_path}")


def make_load_checkpoint_fn(model, verbose: bool = True) -> Callable:
    """
    Build load_checkpoint_fn(path) for IterationController on ROLLBACK.
    Same in-place load as run_grpo_round uses for checkpoint_path.
    """
    def load_checkpoint_fn(checkpoint_path: str) -> None:
        load_lora_checkpoint(model, checkpoint_path, verbose=verbose)

    return load_checkpoint_fn


# ============================================================
# § 1  SEED PROGRAMS
# ============================================================
# Correct implementations + their test suites. Bugs get injected
# into these to produce training tasks.
#
# IMPORTANT: these functions are deliberately DIFFERENT from the ones
# in the frozen eval set. Overlap between training and eval seeds would
# leak the eval distribution into training and inflate frozen eval scores.
# ============================================================

SEED_PROGRAMS = [
    {
        "name": "find_max",
        "code": (
            "def find_max(lst):\n"
            '    """Return the largest element of a non-empty list."""\n'
            "    best = lst[0]\n"
            "    for x in lst:\n"
            "        if x > best:\n"
            "            best = x\n"
            "    return best\n"
        ),
        "test": (
            "from solution import find_max\n\n"
            "def test_basic():\n    assert find_max([1, 5, 3]) == 5\n\n"
            "def test_single():\n    assert find_max([7]) == 7\n\n"
            "def test_negatives():\n    assert find_max([-5, -2, -9]) == -2\n\n"
            "def test_first_is_max():\n    assert find_max([10, 1, 2]) == 10\n\n"
            "def test_last_is_max():\n    assert find_max([1, 2, 10]) == 10\n"
        ),
    },
    {
        "name": "reverse_words",
        "code": (
            "def reverse_words(s):\n"
            '    """Reverse the order of words in a sentence."""\n'
            "    words = s.split()\n"
            "    return ' '.join(words[::-1])\n"
        ),
        "test": (
            "from solution import reverse_words\n\n"
            "def test_basic():\n    assert reverse_words('hello world') == 'world hello'\n\n"
            "def test_three():\n    assert reverse_words('a b c') == 'c b a'\n\n"
            "def test_single():\n    assert reverse_words('solo') == 'solo'\n\n"
            "def test_empty():\n    assert reverse_words('') == ''\n"
        ),
    },
    {
        "name": "factorial",
        "code": (
            "def factorial(n):\n"
            '    """Return n! for n >= 0."""\n'
            "    result = 1\n"
            "    for i in range(1, n + 1):\n"
            "        result = result * i\n"
            "    return result\n"
        ),
        "test": (
            "from solution import factorial\n\n"
            "def test_zero():\n    assert factorial(0) == 1\n\n"
            "def test_one():\n    assert factorial(1) == 1\n\n"
            "def test_five():\n    assert factorial(5) == 120\n\n"
            "def test_seven():\n    assert factorial(7) == 5040\n"
        ),
    },
    {
        "name": "remove_duplicates",
        "code": (
            "def remove_duplicates(lst):\n"
            '    """Return list with duplicates removed, order preserved."""\n'
            "    seen = set()\n"
            "    out = []\n"
            "    for x in lst:\n"
            "        if x not in seen:\n"
            "            seen.add(x)\n"
            "            out.append(x)\n"
            "    return out\n"
        ),
        "test": (
            "from solution import remove_duplicates\n\n"
            "def test_basic():\n    assert remove_duplicates([1, 2, 2, 3]) == [1, 2, 3]\n\n"
            "def test_no_dupes():\n    assert remove_duplicates([1, 2, 3]) == [1, 2, 3]\n\n"
            "def test_all_same():\n    assert remove_duplicates([5, 5, 5]) == [5]\n\n"
            "def test_empty():\n    assert remove_duplicates([]) == []\n\n"
            "def test_order():\n    assert remove_duplicates([3, 1, 3, 2]) == [3, 1, 2]\n"
        ),
    },
    {
        "name": "is_anagram",
        "code": (
            "def is_anagram(a, b):\n"
            '    """Return True if a and b are anagrams (case-insensitive)."""\n'
            "    return sorted(a.lower()) == sorted(b.lower())\n"
        ),
        "test": (
            "from solution import is_anagram\n\n"
            "def test_basic():\n    assert is_anagram('listen', 'silent') == True\n\n"
            "def test_case():\n    assert is_anagram('Listen', 'Silent') == True\n\n"
            "def test_not_anagram():\n    assert is_anagram('hello', 'world') == False\n\n"
            "def test_different_length():\n    assert is_anagram('abc', 'abcd') == False\n\n"
            "def test_empty():\n    assert is_anagram('', '') == True\n"
        ),
    },
    {
        "name": "chunk_list",
        "code": (
            "def chunk_list(lst, size):\n"
            '    """Split lst into consecutive chunks of length `size`."""\n'
            "    out = []\n"
            "    for i in range(0, len(lst), size):\n"
            "        out.append(lst[i:i + size])\n"
            "    return out\n"
        ),
        "test": (
            "from solution import chunk_list\n\n"
            "def test_even():\n    assert chunk_list([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]\n\n"
            "def test_uneven():\n    assert chunk_list([1, 2, 3], 2) == [[1, 2], [3]]\n\n"
            "def test_size_one():\n    assert chunk_list([1, 2], 1) == [[1], [2]]\n\n"
            "def test_empty():\n    assert chunk_list([], 3) == []\n\n"
            "def test_size_larger():\n    assert chunk_list([1, 2], 5) == [[1, 2]]\n"
        ),
    },
    {
        "name": "running_total",
        "code": (
            "def running_total(lst):\n"
            '    """Return cumulative sums: [1,2,3] -> [1,3,6]."""\n'
            "    out = []\n"
            "    total = 0\n"
            "    for x in lst:\n"
            "        total += x\n"
            "        out.append(total)\n"
            "    return out\n"
        ),
        "test": (
            "from solution import running_total\n\n"
            "def test_basic():\n    assert running_total([1, 2, 3]) == [1, 3, 6]\n\n"
            "def test_single():\n    assert running_total([5]) == [5]\n\n"
            "def test_empty():\n    assert running_total([]) == []\n\n"
            "def test_negatives():\n    assert running_total([1, -1, 2]) == [1, 0, 2]\n"
        ),
    },
    {
        "name": "Stack",
        "code": (
            "class Stack:\n"
            '    """LIFO stack."""\n'
            "    def __init__(self):\n"
            "        self.items = []\n\n"
            "    def push(self, x):\n"
            "        self.items.append(x)\n\n"
            "    def pop(self):\n"
            "        if not self.items:\n"
            "            return None\n"
            "        return self.items.pop()\n\n"
            "    def peek(self):\n"
            "        if not self.items:\n"
            "            return None\n"
            "        return self.items[-1]\n\n"
            "    def size(self):\n"
            "        return len(self.items)\n"
        ),
        "test": (
            "from solution import Stack\n\n"
            "def test_lifo():\n"
            "    s = Stack()\n    s.push(1)\n    s.push(2)\n"
            "    assert s.pop() == 2\n    assert s.pop() == 1\n\n"
            "def test_peek():\n"
            "    s = Stack()\n    s.push(9)\n"
            "    assert s.peek() == 9\n    assert s.size() == 1\n\n"
            "def test_empty_pop():\n"
            "    s = Stack()\n    assert s.pop() is None\n\n"
            "def test_size():\n"
            "    s = Stack()\n    s.push(1)\n    s.push(2)\n    assert s.size() == 2\n"
        ),
    },
]


# ============================================================
# § 2  MUTATIONS
# ============================================================
# Each mutation is a literal string replacement plus metadata.
# A mutation only applies if `find` appears in the seed code.
# Every generated task is validated (§3) — mutations that don't
# actually break the tests are discarded, so a bad rule here
# costs coverage, never correctness.
# ============================================================

MUTATIONS = [
    # ── easy: single-token logic flips ──────────────────────
    {"id": "cmp_gt_lt",     "find": "> best",      "replace": "< best",
     "difficulty": "easy",   "hint": "comparison operator reversed"},
    {"id": "slice_rev",     "find": "[::-1]",      "replace": "[::1]",
     "difficulty": "easy",   "hint": "slice no longer reverses"},
    {"id": "accum_assign",  "find": "total += x",  "replace": "total = x",
     "difficulty": "easy",   "hint": "accumulator overwritten instead of added"},
    {"id": "index_last",    "find": "self.items[-1]", "replace": "self.items[0]",
     "difficulty": "easy",   "hint": "wrong end of list indexed"},
    {"id": "not_in_flip",   "find": "if x not in seen", "replace": "if x in seen",
     "difficulty": "easy",   "hint": "membership test inverted"},

    # ── medium: off-by-one and boundary errors ──────────────
    {"id": "range_off_by_one", "find": "range(1, n + 1)", "replace": "range(1, n)",
     "difficulty": "medium", "hint": "loop bound excludes final value"},
    {"id": "chunk_off",     "find": "lst[i:i + size]", "replace": "lst[i:i + size - 1]",
     "difficulty": "medium", "hint": "chunk width off by one"},
    {"id": "step_off",      "find": "range(0, len(lst), size)", "replace": "range(0, len(lst), size + 1)",
     "difficulty": "medium", "hint": "loop step incorrect"},
    {"id": "seed_wrong",    "find": "best = lst[0]", "replace": "best = 0",
     "difficulty": "medium", "hint": "accumulator initialised to a constant, not first element"},
    {"id": "pop_wrong_end", "find": "return self.items.pop()", "replace": "return self.items.pop(0)",
     "difficulty": "medium", "hint": "removes from wrong end — FIFO not LIFO"},

    # ── hard: subtler semantic changes ──────────────────────
    {"id": "sort_one_side", "find": "sorted(a.lower()) == sorted(b.lower())",
     "replace": "sorted(a.lower()) == list(b.lower())",
     "difficulty": "hard",   "hint": "only one operand normalised before comparison"},
    {"id": "mul_to_add",    "find": "result = result * i", "replace": "result = result + i",
     "difficulty": "hard",   "hint": "wrong arithmetic operator in accumulation"},
    {"id": "append_before", "find": "        total += x\n        out.append(total)",
     "replace": "        out.append(total)\n        total += x",
     "difficulty": "hard",   "hint": "statement order swapped — values lag by one"},
    {"id": "shared_state",  "find": "    def __init__(self):\n        self.items = []",
     "replace": "    items = []\n\n    def __init__(self):\n        pass",
     "difficulty": "hard",   "hint": "instance state became class state"},
]


# ============================================================
# § 3  TASK BANK BUILDER
# ============================================================

def _passes_all(code: str, test_code: str) -> tuple:
    """Return (all_passed, pass_rate) for code against test_code."""
    r = _verify(code, {"test_code": test_code})
    if not r["compiles"] or r["tests_total"] == 0:
        return False, 0.0
    return (r["tests_passed"] == r["tests_total"]), r["test_pass_rate"]


def build_task_bank(validate: bool = True, verbose: bool = True) -> list:
    """
    Generate synthetic bug_fix tasks by applying every applicable mutation
    to every seed program.

    Validation (on by default) enforces two invariants per candidate task:
      1. The ORIGINAL seed passes 100% of its own tests.
         A seed that fails its own tests is a broken seed, not a task.
      2. The MUTATED code fails at least one test.
         A mutation that leaves all tests green is not a bug — the test
         suite simply doesn't cover it. Keeping it would teach the model
         that "change nothing" earns full reward.

    Tasks failing either invariant are discarded and reported.

    Returns a list of tasks in the normalized schema (design doc §4.1).
    """
    tasks = []
    discarded = []

    for seed in SEED_PROGRAMS:
        if validate:
            ok, rate = _passes_all(seed["code"], seed["test"])
            if not ok:
                discarded.append((seed["name"], "SEED_SELF_FAIL", f"pass_rate={rate:.2f}"))
                if verbose:
                    print(f"  ✗ SEED BROKEN: {seed['name']} fails its own tests "
                          f"(pass_rate={rate:.2f}) — skipping all its mutations")
                continue

        for mut in MUTATIONS:
            if mut["find"] not in seed["code"]:
                continue   # mutation not applicable to this seed

            buggy = seed["code"].replace(mut["find"], mut["replace"], 1)

            if validate:
                all_pass, rate = _passes_all(buggy, seed["test"])
                if all_pass:
                    discarded.append((f"{seed['name']}::{mut['id']}",
                                      "MUTATION_NOT_A_BUG", "all tests still pass"))
                    if verbose:
                        print(f"  ✗ {seed['name']}::{mut['id']} — tests still pass, discarded")
                    continue

            tasks.append({
                "task_id":      f"train_{seed['name']}_{mut['id']}",
                "task_type":    "bug_fix",
                "language":     "python",
                "difficulty":   mut["difficulty"],
                "action_space": "single_shot",
                "source":       "synthetic_inject",
                "frozen_eval":  False,
                "issue_description": (
                    f"{seed['name']} produces incorrect results. "
                    f"Symptom: {mut['hint']}."
                ),
                "buggy_code": buggy,
                "test_code":  seed["test"],
                # kept for analysis only — never shown to the model
                "_seed":      seed["name"],
                "_mutation":  mut["id"],
            })

    if verbose:
        from collections import Counter
        by_diff = Counter(t["difficulty"] for t in tasks)
        print(f"\n[TaskBank] Built {len(tasks)} validated tasks "
              f"(easy={by_diff['easy']}, medium={by_diff['medium']}, hard={by_diff['hard']})")
        if discarded:
            print(f"[TaskBank] Discarded {len(discarded)} candidates during validation")

    return tasks


# ============================================================
# § 4  TASK SAMPLER
# ============================================================

class TaskSampler:
    """
    Draws training batches from the task bank, honouring the curriculum
    weights supplied by Phase 3's CurriculumManager.

    Weights arrive as raw multipliers, e.g.
        {"difficulty": {"easy": 1.0, "medium": 1.5, "hard": 2.0}, ...}
    They are normalised into a probability distribution per draw.
    """

    def __init__(self, tasks: list, seed: Optional[int] = None):
        if not tasks:
            raise ValueError("TaskSampler received an empty task bank.")
        self.tasks = tasks
        self.rng   = random.Random(seed)

    def sample(self, n: int, task_weights: Optional[dict] = None) -> list:
        """
        Draw n tasks with replacement, weighted by curriculum.
        Falls back to uniform sampling if no weights are supplied.
        """
        if not task_weights:
            return [self.rng.choice(self.tasks) for _ in range(n)]

        diff_w = task_weights.get("difficulty", {})
        cat_w  = task_weights.get("category", {})
        src_w  = task_weights.get("source", {})

        weights = []
        for t in self.tasks:
            w = (diff_w.get(t["difficulty"], 1.0)
                 * cat_w.get(t["task_type"], 1.0)
                 * src_w.get(t["source"], 1.0))
            weights.append(max(w, 0.0))

        if sum(weights) <= 0:
            # Every category zeroed out — degrade to uniform rather than crash.
            print("[TaskSampler] WARNING: all curriculum weights are zero; "
                  "falling back to uniform sampling.")
            return [self.rng.choice(self.tasks) for _ in range(n)]

        return self.rng.choices(self.tasks, weights=weights, k=n)

    def stats(self, sampled: list) -> dict:
        """Difficulty breakdown of a sampled batch — useful for logging."""
        from collections import Counter
        c = Counter(t["difficulty"] for t in sampled)
        return {d: c.get(d, 0) for d in ["easy", "medium", "hard"]}


# ============================================================
# § 5  REWARD FUNCTION
# ============================================================

def build_prompt(task: dict) -> str:
    """
    Prompt format. MUST match FrozenEvalRunner._build_prompt in
    phase3_controller.py — a mismatch means the model is trained on one
    prompt format and evaluated on another.
    """
    return (
        f"You are fixing a bug in a Python function.\n\n"
        f"ISSUE: {task['issue_description']}\n\n"
        f"BUGGY CODE:\n```python\n{task['buggy_code']}\n```\n\n"
        f"Output ONLY the corrected function as a Python code block. "
        f"No explanation, no commentary.\n"
    )


# Populated per-round so the TRL reward callback can resolve prompt -> task.
_PROMPT_TO_TASK = {}


def reward_fn(completions, **kwargs) -> list:
    """
    TRL GRPOTrainer reward callback.

    TRL passes `completions` (list of generated strings) plus every dataset
    column as a keyword argument. We use the `prompt` column to look up which
    task each completion belongs to, then score with the shared verifier.

    Returns one float per completion.
    """
    prompts = kwargs.get("prompt") or kwargs.get("prompts") or []
    rewards = []

    for i, completion in enumerate(completions):
        # Completions may be plain strings or chat-style [{"role","content"}].
        if isinstance(completion, list) and completion and isinstance(completion[0], dict):
            text = completion[0].get("content", "")
        else:
            text = completion if isinstance(completion, str) else str(completion)

        prompt = prompts[i] if i < len(prompts) else None
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], dict):
            prompt = prompt[0].get("content", "")

        task = _PROMPT_TO_TASK.get(prompt)
        if task is None:
            rewards.append(0.0)
            continue

        try:
            result = _verify(_extract_code(text), task)
            rewards.append(float(result["reward"]))
        except Exception:
            rewards.append(0.0)   # timeout, crash, anything — no reward

    return rewards


# ============================================================
# § 6  GRPO ROUND
# ============================================================

# Defaults tuned for Gemma E2B (4.65B, 4-bit) on a Colab T4.
# Raise num_generations and batch size on larger GPUs.
DEFAULT_GRPO_CONFIG = {
    "num_generations":             4,      # GRPO group size (advantage baseline)
    "max_completion_length":       256,
    # max_prompt_length removed in TRL v0.28.0 — filter dataset before training instead
    "learning_rate":               1e-5,
    "beta":                        0.04,   # KL penalty coefficient
    "per_device_train_batch_size": 4,      # must be divisible by num_generations
    "gradient_accumulation_steps": 4,
    "max_steps":                   30,     # per RSI round — keep small early on
    "logging_steps":               1,
    "save_strategy":               "no",   # we save the adapter ourselves
    "report_to":                   [],
    "bf16":                        False,  # T4 has no bf16; set True on A100+
    "fp16":                        False,  # Gemma 4 native dtype is bf16; fp16 AMP
                                           # GradScaler crashes on T4 with bf16 tensors.
                                           # 4-bit quant handles memory — AMP not needed.
}


def _extract_metrics(log_history: list) -> dict:
    """
    Pull reward / KL / variance out of TRL's log history.

    Metric key names have moved between TRL versions, so each is resolved
    against a list of candidates rather than a single hardcoded name.
    Anything unresolvable comes back as 0.0 — the controller then sees a
    conservative value rather than a crash.
    """
    def series(candidates):
        for key in candidates:
            vals = [e[key] for e in log_history if key in e and isinstance(e[key], (int, float))]
            if vals:
                return vals
        return []

    rewards   = series(["reward", "rewards/reward_fn", "train/reward"])
    reward_sd = series(["reward_std", "rewards/reward_fn/std", "train/reward_std"])
    kls       = series(["kl", "objective/kl", "train/kl"])

    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0

    # Prefer TRL's own std if present; otherwise derive variance from the
    # spread of per-step mean rewards (a weaker but non-zero signal).
    if reward_sd:
        variance = mean([s ** 2 for s in reward_sd])
    elif len(rewards) > 1:
        variance = statistics.pvariance(rewards)
    else:
        variance = 0.0

    return {
        "train_reward_mean":  round(mean(rewards), 6),
        "kl_divergence_mean": round(mean(kls), 6),
        "reward_variance":    round(variance, 6),
        "steps_logged":       len(rewards),
    }


def make_grpo_round_fn(
    model,
    tokenizer,
    base_dir: str,
    task_bank: Optional[list] = None,
    grpo_config: Optional[dict] = None,
    tasks_per_round: int = 16,
    verbose: bool = True,
) -> Callable:
    """
    Build the run_grpo_round function that Phase 3's controller calls.

    Args:
        model:            PEFT-wrapped model (from the Phase 1 notebook)
        tokenizer:        matching tokenizer
        base_dir:         project root — checkpoints land in base_dir/checkpoints/
        task_bank:        pre-built task list; built + validated here if None
        grpo_config:      overrides merged over DEFAULT_GRPO_CONFIG
        tasks_per_round:  distinct prompts sampled per RSI round
        verbose:          print progress

    Returns:
        run_grpo_round(round_number, task_weights, checkpoint_path) -> dict
        matching the Phase 3 interface contract exactly.
    """
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    bank    = task_bank if task_bank is not None else build_task_bank(verbose=verbose)
    sampler = TaskSampler(bank)
    cfg     = {**DEFAULT_GRPO_CONFIG, **(grpo_config or {})}

    def run_grpo_round(round_number: int, task_weights: dict,
                       checkpoint_path: Optional[str]) -> dict:
        global _PROMPT_TO_TASK

        # 0. Resume from the controller's best adapter (PROMOTE / ROLLBACK)
        if checkpoint_path:
            load_lora_checkpoint(model, checkpoint_path, verbose=verbose)

        # 1. Sample this round's tasks according to the curriculum
        sampled = sampler.sample(tasks_per_round, task_weights)
        if verbose:
            print(f"  [GRPO] Round {round_number}: sampled {len(sampled)} tasks "
                  f"{sampler.stats(sampled)}")

        # 2. Build prompts and the prompt -> task lookup the reward fn needs
        _PROMPT_TO_TASK = {}
        prompts = []
        for t in sampled:
            p = build_prompt(t)
            _PROMPT_TO_TASK[p] = t
            prompts.append(p)

        dataset = Dataset.from_dict({"prompt": prompts})

        # Filter out prompts that exceed the desired max prompt length.
        # TRL v0.28+ removed GRPOConfig.max_prompt_length; pre-filtering is
        # now the caller's responsibility.
        max_prompt_len = cfg.pop("max_prompt_length", 512)
        dataset = dataset.filter(
            lambda x: len(tokenizer(x["prompt"], add_special_tokens=False)["input_ids"]) <= max_prompt_len
        )
        if verbose and len(dataset) < len(prompts):
            print(f"  [GRPO] Filtered {len(prompts) - len(dataset)} prompts exceeding {max_prompt_len} tokens.")

        # 3. Configure and run GRPO
        out_dir = os.path.join(base_dir, "checkpoints", f"_grpo_tmp_round_{round_number:03d}")
        args = GRPOConfig(output_dir=out_dir, **cfg)

        trainer = GRPOTrainer(
            model=model,
            reward_funcs=[reward_fn],
            args=args,
            train_dataset=dataset,
        )
        trainer.train()

        # 4. Save the adapter where Phase 3's CheckpointManager expects it
        ckpt_path = os.path.join(base_dir, "checkpoints", f"adapter_round_{round_number:03d}")
        os.makedirs(ckpt_path, exist_ok=True)
        trainer.model.save_pretrained(ckpt_path)
        tokenizer.save_pretrained(ckpt_path)

        # 5. Extract metrics for the controller's gates and drift detector
        metrics = _extract_metrics(trainer.state.log_history)

        if verbose:
            print(f"  [GRPO] reward={metrics['train_reward_mean']:.4f} "
                  f"kl={metrics['kl_divergence_mean']:.4f} "
                  f"var={metrics['reward_variance']:.4f} "
                  f"({metrics['steps_logged']} steps logged)")
            if metrics["steps_logged"] == 0:
                print("  [GRPO] WARNING: no reward metrics found in TRL log history. "
                      "Metric key names likely differ in this TRL version — "
                      "inspect trainer.state.log_history and update _extract_metrics().")

        return {
            "checkpoint_path":    ckpt_path,
            "train_reward_mean":  metrics["train_reward_mean"],
            "kl_divergence_mean": metrics["kl_divergence_mean"],
            "reward_variance":    metrics["reward_variance"],
            "rounds_completed":   cfg["max_steps"],
        }

    return run_grpo_round


def make_generate_fix_fn(model, tokenizer, max_new_tokens: int = 256,
                         temperature: float = 0.7) -> Callable:
    """
    Build the generate_fix function Phase 3's FrozenEvalRunner needs.

    Includes the Gemma-4 tokenizer handling discovered in the Phase 1 notebook
    (apply_chat_template needs tokenize=True + return_dict=True, and the
    attention mask must be passed through explicitly).
    """
    import torch

    def generate_fix(prompt: str) -> str:
        # Ensure inference mode — training may have left the model in train().
        model.eval()

        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        device    = next(model.parameters()).device
        input_ids = inputs["input_ids"].to(device)
        attn      = inputs.get("attention_mask")
        if attn is not None:
            attn = attn.to(device)

        # Use a safe pad_token_id fallback — None causes errors in some
        # transformers versions when do_sample=True.
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id

        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.9,
                pad_token_id=pad_id,
            )
        return tokenizer.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True)

    return generate_fix


# ============================================================
# Standalone test — §1–§5 only (no GPU, no TRL needed)
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  Phase 2 — task bank build + validation")
    print("=" * 60)
    bank = build_task_bank(validate=True, verbose=True)

    print("\n" + "=" * 60)
    print("  Sample task")
    print("=" * 60)
    t = bank[0]
    print(f"id:         {t['task_id']}")
    print(f"difficulty: {t['difficulty']}")
    print(f"issue:      {t['issue_description']}")
    print(f"buggy:\n{t['buggy_code']}")

    print("=" * 60)
    print("  Sampler honours curriculum weights")
    print("=" * 60)
    s = TaskSampler(bank, seed=0)
    uniform = s.sample(60, None)
    print(f"uniform         : {s.stats(uniform)}")
    hard_heavy = s.sample(60, {"difficulty": {"easy": 0.1, "medium": 0.5, "hard": 5.0}})
    print(f"hard-weighted   : {s.stats(hard_heavy)}")
    easy_heavy = s.sample(60, {"difficulty": {"easy": 5.0, "medium": 0.5, "hard": 0.1}})
    print(f"easy-weighted   : {s.stats(easy_heavy)}")

    print("\n" + "=" * 60)
    print("  Reward function")
    print("=" * 60)
    task   = bank[0]
    prompt = build_prompt(task)
    _PROMPT_TO_TASK = {prompt: task}
    globals()["_PROMPT_TO_TASK"] = _PROMPT_TO_TASK

    seed_code = next(s["code"] for s in SEED_PROGRAMS if s["name"] == task["_seed"])
    good = f"```python\n{seed_code}```"
    bad  = f"```python\n{task['buggy_code']}```"
    junk = "```python\ndef broken(:\n```"

    r = reward_fn([good, bad, junk], prompt=[prompt, prompt, prompt])
    print(f"correct fix   -> {r[0]:.2f}  (expect 1.00)")
    print(f"unchanged bug -> {r[1]:.2f}  (expect < 1.00)")
    print(f"syntax error  -> {r[2]:.2f}  (expect 0.00)")