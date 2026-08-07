"""
frozen_eval_runner.py — Phase 3, Track A2
==========================================
Runs the frozen held-out evaluation set against a given model checkpoint.
Returns per-category scores used by the Iteration Controller to make
checkpoint promotion decisions.

Depends on:
  - frozen_eval_tasks.py  (task definitions)
  - The Phase 1 verifier logic (inline here, so this file is self-contained)

Does NOT depend on:
  - Phase 2 training code
  - Any GPU / model loading

At Phase 2 integration time, the `generate_fix_fn` parameter is wired to
Phase 2's generate_fix() function. Until then, you can run this with a
stub or a hardcoded correct answer to test the eval pipeline standalone.
"""

import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from typing import Callable, Optional

try:
    from phase3.frozen_eval_tasks import get_frozen_tasks
except ImportError:
    from frozen_eval_tasks import get_frozen_tasks


# ---------------------------------------------------------------------------
# Verifier (same logic as Phase 1 — inline here so runner is self-contained)
# ---------------------------------------------------------------------------
def _verify(fixed_code: str, task: dict) -> dict:
    """
    Run fixed_code against the task's test suite in an isolated temp dir.
    Returns a result dict. Matches the Phase 1 verifier contract exactly.
    """
    result = {
        "compiles":       False,
        "tests_passed":   0,
        "tests_total":    0,
        "test_pass_rate": 0.0,
        "reward":         0.0,
        "stdout":         "",
        "stderr":         "",
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        solution_path = os.path.join(tmpdir, "solution.py")
        test_path     = os.path.join(tmpdir, "test_solution.py")

        with open(solution_path, "w") as f:
            f.write(fixed_code)
        with open(test_path, "w") as f:
            f.write(task["test_code"])

        # 1. Compile check
        compile_check = subprocess.run(
            ["python3", "-m", "py_compile", solution_path],
            capture_output=True, text=True, timeout=10
        )
        result["compiles"] = (compile_check.returncode == 0)
        if not result["compiles"]:
            result["stderr"] = compile_check.stderr
            return result

        # 2. Run pytest
        test_run = subprocess.run(
            ["python3", "-m", "pytest", test_path, "-v", "--tb=short"],
            capture_output=True, text=True, timeout=30, cwd=tmpdir
        )
        result["stdout"] = test_run.stdout
        result["stderr"] = test_run.stderr

        passed = test_run.stdout.count(" PASSED")
        failed = test_run.stdout.count(" FAILED")
        total  = passed + failed

        result["tests_passed"]   = passed
        result["tests_total"]    = total
        result["test_pass_rate"] = (passed / total) if total > 0 else 0.0
        result["reward"]         = result["test_pass_rate"]

    return result


def _extract_code(raw_output: str) -> str:
    """Pull first python code block from model output, same as Phase 1."""
    match = re.search(r"```python\s*(.*?)```", raw_output, re.DOTALL)
    if match:
        return match.group(1).strip()
    return raw_output.strip()


# ---------------------------------------------------------------------------
# FrozenEvalRunner
# ---------------------------------------------------------------------------
class FrozenEvalRunner:
    """
    Runs all frozen eval tasks through a generate_fix function and scores them.

    Usage:
        runner = FrozenEvalRunner(generate_fix_fn=your_model_generate_fn)
        results = runner.run()
        score   = results["composite_score"]   # used for checkpoint promotion

    generate_fix_fn signature:
        def generate_fix(prompt: str) -> str
        (Takes a prompt string, returns raw model output string.)

    Stub usage (no model needed, for testing the eval pipeline):
        runner = FrozenEvalRunner(generate_fix_fn=None, stub_correct=True)
    """

    def __init__(
        self,
        generate_fix_fn: Optional[Callable] = None,
        stub_correct: bool = False,
        log_dir: Optional[str] = None,
    ):
        """
        Args:
            generate_fix_fn:  function(prompt: str) -> str
                              Wire this to Phase 2's generate_fix() at integration time.
            stub_correct:     If True and generate_fix_fn is None, returns the buggy
                              code unchanged (useful to test partial-credit scoring).
            log_dir:          If set, writes per-run results to log_dir/frozen_eval_log.jsonl
        """
        self.generate_fix_fn = generate_fix_fn
        self.stub_correct    = stub_correct
        self.log_dir         = log_dir
        self.tasks           = get_frozen_tasks()

        if generate_fix_fn is None and not stub_correct:
            print("[FrozenEvalRunner] WARNING: no generate_fix_fn provided and stub_correct=False. "
                  "All tasks will return empty output (reward=0). "
                  "Pass stub_correct=True to test the pipeline without a model.")

    def _build_prompt(self, task: dict) -> str:
        return (
            f"You are fixing a bug in a Python function.\n\n"
            f"ISSUE: {task['issue_description']}\n\n"
            f"BUGGY CODE:\n```python\n{task['buggy_code']}\n```\n\n"
            f"Output ONLY the corrected function as a Python code block. "
            f"No explanation, no commentary.\n"
        )

    def _get_fixed_code(self, task: dict) -> str:
        """Get the model's proposed fix for a task."""
        if self.generate_fix_fn is not None:
            prompt    = self._build_prompt(task)
            raw       = self.generate_fix_fn(prompt)
            return _extract_code(raw)

        if self.stub_correct:
            # Return the buggy code unchanged — tests will partially pass or fail
            # depending on the bug severity, giving non-trivial partial-credit scores
            return task["buggy_code"]

        return ""   # no model, no stub: empty output → compile fails → reward 0

    def run(self, verbose: bool = True) -> dict:
        """
        Run all frozen eval tasks. Returns a results dict:
        {
            "composite_score":  float,          <- primary signal for checkpoint promotion
            "by_difficulty":    {               <- per-difficulty breakdown
                "easy":   {"score": float, "tasks_run": int, "tasks_passed": int},
                "medium": {...},
                "hard":   {...},
            },
            "by_task": [                        <- per-task detail
                {"task_id": str, "difficulty": str, "reward": float, "tests_passed": int, ...},
                ...
            ],
            "timestamp":    str,
            "tasks_total":  int,
        }
        """
        # Free GPU memory left over from training before running inference.
        if self.generate_fix_fn is not None:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    if verbose:
                        free_gb = torch.cuda.mem_get_info()[0] / 1e9
                        print(f"[FrozenEvalRunner] GPU memory free before eval: {free_gb:.2f} GB")
            except Exception:
                pass

            # Smoke-test: one generation call before the eval loop so that
            # any crash (OOM, CUDA error, etc.) is immediately visible.
            if verbose:
                print("[FrozenEvalRunner] Smoke-testing generate_fix_fn on task 0...")
            try:
                _smoke_prompt = self._build_prompt(self.tasks[0])
                _smoke_raw    = self.generate_fix_fn(_smoke_prompt)
                _smoke_code   = _extract_code(_smoke_raw)
                print(f"[FrozenEvalRunner] Smoke-test raw output (first 300 chars):\n"
                      f"{repr(_smoke_raw[:300])}")
                print(f"[FrozenEvalRunner] Extracted code (first 200 chars):\n"
                      f"{repr(_smoke_code[:200])}")
            except Exception as _e:
                import traceback
                print(f"[FrozenEvalRunner] SMOKE-TEST FAILED — generate_fix_fn raised:\n"
                      f"{traceback.format_exc()}")
                print("[FrozenEvalRunner] All frozen eval tasks will return reward=0. "
                      "Fix generate_fix_fn before continuing.")

        if verbose:
            print(f"\n[FrozenEvalRunner] Running {len(self.tasks)} frozen eval tasks...")

        by_difficulty = defaultdict(lambda: {"rewards": [], "passed": 0, "total": 0})
        by_task       = []

        for i, task in enumerate(self.tasks):
            if verbose:
                print(f"  [{i+1:02d}/{len(self.tasks)}] {task['task_id']} ({task['difficulty']}) ... ", end="", flush=True)

            try:
                fixed_code = self._get_fixed_code(task)
                result     = _verify(fixed_code, task)
            except Exception as e:
                import traceback
                result = {
                    "compiles": False, "tests_passed": 0, "tests_total": 0,
                    "test_pass_rate": 0.0, "reward": 0.0,
                    "stdout": "", "stderr": traceback.format_exc(),
                }
                if verbose:
                    print(f"EXCEPTION: {e}")

            diff = task["difficulty"]
            by_difficulty[diff]["rewards"].append(result["reward"])
            by_difficulty[diff]["total"]  += 1
            if result["tests_passed"] == result["tests_total"] and result["tests_total"] > 0:
                by_difficulty[diff]["passed"] += 1

            by_task.append({
                "task_id":      task["task_id"],
                "difficulty":   diff,
                "reward":       result["reward"],
                "tests_passed": result["tests_passed"],
                "tests_total":  result["tests_total"],
                "compiles":     result["compiles"],
                "stderr":       result.get("stderr", "")[:500],  # first 500 chars for diagnosis
            })

            if verbose:
                status = "✓" if result["reward"] == 1.0 else f"{result['reward']:.2f}"
                print(status)

        # Composite score: weighted average — hard tasks count more
        difficulty_weights = {"easy": 1.0, "medium": 1.5, "hard": 2.0}
        weighted_sum   = 0.0
        weight_total   = 0.0
        diff_summary   = {}

        for diff, data in by_difficulty.items():
            rewards = data["rewards"]
            mean    = sum(rewards) / len(rewards) if rewards else 0.0
            weight  = difficulty_weights.get(diff, 1.0)
            weighted_sum  += mean * weight * len(rewards)
            weight_total  += weight * len(rewards)
            diff_summary[diff] = {
                "score":        round(mean, 4),
                "tasks_run":    data["total"],
                "tasks_passed": data["passed"],
            }

        composite = weighted_sum / weight_total if weight_total > 0 else 0.0

        results = {
            "composite_score": round(composite, 4),
            "by_difficulty":   diff_summary,
            "by_task":         by_task,
            "timestamp":       datetime.now(timezone.utc).isoformat(),
            "tasks_total":     len(self.tasks),
        }

        if verbose:
            self._print_summary(results)

        if self.log_dir:
            self._log(results)

        return results

    def _print_summary(self, results: dict):
        print(f"\n{'─'*55}")
        print(f"  Frozen Eval Results")
        print(f"  Composite score: {results['composite_score']:.4f}")
        print(f"{'─'*55}")
        for diff in ["easy", "medium", "hard"]:
            if diff in results["by_difficulty"]:
                d = results["by_difficulty"][diff]
                print(f"  {diff:<8}  score={d['score']:.4f}  "
                      f"passed={d['tasks_passed']}/{d['tasks_run']}")
        print(f"{'─'*55}\n")

    def _log(self, results: dict):
        os.makedirs(self.log_dir, exist_ok=True)
        log_path = os.path.join(self.log_dir, "frozen_eval_log.jsonl")
        with open(log_path, "a") as f:
            f.write(json.dumps(results) + "\n")
        print(f"[FrozenEvalRunner] Logged to {log_path}")


# ---------------------------------------------------------------------------
# Quick standalone test — no model needed
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Running frozen eval with stub (no model) to test pipeline...")
    runner = FrozenEvalRunner(stub_correct=True, log_dir="/tmp/phase3_test_logs")
    results = runner.run(verbose=True)
    print(f"Composite score (stub): {results['composite_score']}")
