"""
iteration_controller.py — Phase 3
==================================
The RSI outer loop. Wires together CheckpointManager, FrozenEvalRunner,
CurriculumManager, and DriftDetector into a state machine that runs
RL rounds repeatedly and makes checkpoint promotion decisions.

State machine:
    IDLE → RUN_RL_ROUND → EVALUATE → DECIDE → [PROMOTE | ROLLBACK] → UPDATE_CURRICULUM → IDLE

This controller is deliberately rule-based — NOT a learned agent.
Every decision is deterministic given the metrics. This is intentional
per the design doc (Section 8.1): making the controller itself learned
is a much later concern and introduces alignment risks that are premature.

Phase 2 integration:
    The controller calls run_rl_round_fn() which is a STUB until your friend
    finishes Phase 2. Swap the stub for the real function when ready.
    See _stub_rl_round() below for the expected interface.

Usage (on Colab, after Phase 2 is ready):
    from phase3.iteration_controller import IterationController

    controller = IterationController(
        base_dir="/content/drive/MyDrive/self_improving_rl",
        generate_fix_fn=make_generate_fix_fn(model, tokenizer),
        run_rl_round_fn=make_grpo_round_fn(model, tokenizer, PROJECT_DIR),
        load_checkpoint_fn=make_load_checkpoint_fn(model),
        max_rounds=20,
    )
    controller.run()
"""

import json
import os
import time
from datetime import datetime, timezone
from typing import Callable, Optional

try:
    from phase3.checkpoint_manager import CheckpointManager
    from phase3.curriculum_manager import CurriculumManager
    from phase3.drift_detector import DriftDetector, DriftFlag
    from phase3.frozen_eval_runner import FrozenEvalRunner
except ImportError:
    from checkpoint_manager import CheckpointManager
    from curriculum_manager import CurriculumManager
    from drift_detector import DriftDetector, DriftFlag
    from frozen_eval_runner import FrozenEvalRunner


# ---------------------------------------------------------------------------
# Promotion gate thresholds (from design doc Section 8.2 — tunable)
# ---------------------------------------------------------------------------
GATE_FROZEN_EVAL_MIN_IMPROVEMENT = 0.01    # must improve by >= 1%
GATE_KL_MAX                      = 0.10    # KL divergence ceiling for promotion
GATE_EASY_REGRESSION_MAX         = 0.03    # easy/medium must not drop > 3%
GATE_SHORTCUT_RATE_MAX           = 0.02    # < 2% judge-flagged shortcuts (stub: always 0)
EVAL_EVERY_N_ROUNDS              = 1       # run frozen eval every N RL rounds (start at 1; relax later)
RLHF_ANCHOR_EVERY_N_ROUNDS       = 10      # re-anchor every K rounds if no drift triggered it earlier
MAX_ROLLBACK_BEFORE_HALT         = 3       # halt if we roll back this many times in a row


# ---------------------------------------------------------------------------
# Controller state machine
# ---------------------------------------------------------------------------
class IterationController:
    """
    Runs the RSI loop: RL round → eval → decide → update curriculum → repeat.

    Args:
        base_dir:           project root (Drive path or local)
        generate_fix_fn:    function(prompt: str) -> str — Phase 2's inference function
        run_rl_round_fn:    function(round_number, task_weights, checkpoint_path) -> RLRoundResult
                            STUB until Phase 2 is ready — see _stub_rl_round()
        load_checkpoint_fn: optional function(checkpoint_path: str) -> None
                            Restores LoRA weights into the live model on ROLLBACK.
                            Wire to phase2.make_load_checkpoint_fn(model).
        max_rounds:         stop after this many RL rounds
        human_gate_fn:      optional callable() -> bool for human sign-off on large model promotions
                            If None, human gate is skipped (fine for 1B model)
        verbose:            print detailed logs
    """

    def __init__(
        self,
        base_dir:            str,
        generate_fix_fn:     Optional[Callable] = None,
        run_rl_round_fn:     Optional[Callable] = None,
        load_checkpoint_fn:  Optional[Callable] = None,
        max_rounds:          int = 20,
        human_gate_fn:       Optional[Callable] = None,
        verbose:             bool = True,
    ):
        self.base_dir           = base_dir
        self.generate_fix_fn    = generate_fix_fn
        self.run_rl_round_fn    = run_rl_round_fn or self._stub_rl_round
        self.load_checkpoint_fn = load_checkpoint_fn
        self.max_rounds         = max_rounds
        self.human_gate_fn      = human_gate_fn
        self.verbose            = verbose

        # Sub-components
        self.checkpoint_mgr  = CheckpointManager(base_dir=base_dir)
        self.curriculum_mgr  = CurriculumManager(
            state_path=os.path.join(base_dir, "curriculum_state.json")
        )
        self.drift_detector  = DriftDetector()
        self.eval_runner     = FrozenEvalRunner(
            generate_fix_fn=generate_fix_fn,
            stub_correct=(generate_fix_fn is None),
            log_dir=os.path.join(base_dir, "logs"),
        )

        # Controller state
        self._round_history      = []   # list of round dicts for DriftDetector
        self._consecutive_rollbacks = 0
        self._rounds_since_anchor   = 0
        self._controller_log_path   = os.path.join(base_dir, "logs", "controller_log.jsonl")
        os.makedirs(os.path.join(base_dir, "logs"), exist_ok=True)

        self._log("controller_init", {"base_dir": base_dir, "max_rounds": max_rounds})

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self):
        """
        Run the full RSI loop for up to max_rounds.
        Safe to resume after a Colab restart — picks up from last checkpoint.
        """
        current_round = len(self.checkpoint_mgr.get_history())
        self._print(f"\n{'='*60}")
        self._print(f"  Starting RSI loop from round {current_round + 1}")
        self._print(f"  Max rounds: {self.max_rounds}")
        self._print(f"{'='*60}\n")

        for rnd in range(current_round + 1, self.max_rounds + 1):

            # ── HALT check ─────────────────────────────────────────
            if self._consecutive_rollbacks >= MAX_ROLLBACK_BEFORE_HALT:
                self._print(f"\n🛑 HALTING: {self._consecutive_rollbacks} consecutive rollbacks. "
                            f"Manual intervention required.")
                self._log("halt", {"reason": "consecutive_rollbacks", "round": rnd})
                break

            self._print(f"\n{'─'*60}")
            self._print(f"  ROUND {rnd}")
            self._print(f"{'─'*60}")

            # ── STEP 1: RUN RL ROUND ───────────────────────────────
            self._print(f"\n[Step 1/4] Running RL round {rnd}...")
            weights  = self.curriculum_mgr.get_sampling_weights()
            best_ckpt = self.checkpoint_mgr.get_best()
            best_path = best_ckpt["path"] if best_ckpt else None

            try:
                rl_result = self.run_rl_round_fn(
                    round_number=rnd,
                    task_weights=weights,
                    checkpoint_path=best_path,
                )
            except Exception as e:
                self._print(f"  RL round failed with exception: {e}")
                self._log("rl_round_error", {"round": rnd, "error": str(e)})
                continue

            # ── STEP 2: REGISTER CHECKPOINT ───────────────────────
            checkpoint_id = self.checkpoint_mgr.register(
                round_number=rnd,
                checkpoint_path=rl_result["checkpoint_path"],
                train_reward_mean=rl_result["train_reward_mean"],
                kl_divergence_mean=rl_result["kl_divergence_mean"],
            )

            # ── STEP 3: EVALUATE (every N rounds) ─────────────────
            run_eval = (rnd % EVAL_EVERY_N_ROUNDS == 0)
            frozen_eval_score   = None
            scores_by_difficulty = {}

            if run_eval:
                self._print(f"\n[Step 2/4] Running frozen eval...")
                eval_results = self.eval_runner.run(verbose=self.verbose)
                frozen_eval_score    = eval_results["composite_score"]
                scores_by_difficulty = {
                    diff: data["score"]
                    for diff, data in eval_results["by_difficulty"].items()
                }

                self.checkpoint_mgr.update_frozen_eval_score(checkpoint_id, frozen_eval_score)
                self.curriculum_mgr.record_eval(rnd, eval_results)
            else:
                self._print(f"\n[Step 2/4] Skipping frozen eval (every {EVAL_EVERY_N_ROUNDS} rounds)")

            # ── STEP 4: DRIFT CHECK ────────────────────────────────
            round_data = {
                "round":                rnd,
                "train_reward_mean":    rl_result["train_reward_mean"],
                "kl_divergence_mean":   rl_result["kl_divergence_mean"],
                "frozen_eval_score":    frozen_eval_score,
                "reward_variance":      rl_result.get("reward_variance", 0.0),
                "scores_by_difficulty": scores_by_difficulty,
            }
            self._round_history.append(round_data)

            drift_flag = self.drift_detector.check(self._round_history)
            if drift_flag.flagged:
                self._print(f"\n[Step 3/4] ⚠ Drift detected:")
                self._print(f"  {drift_flag.summary()}")
                self._handle_drift(drift_flag, rnd)
            else:
                self._print(f"\n[Step 3/4] ✓ No drift detected")

            # ── STEP 5: DECIDE ─────────────────────────────────────
            self._print(f"\n[Step 4/4] Checkpoint promotion decision...")

            if run_eval:
                decision, reason = self._promotion_decision(
                    checkpoint_id=checkpoint_id,
                    rl_result=rl_result,
                    frozen_eval_score=frozen_eval_score,
                    scores_by_difficulty=scores_by_difficulty,
                    drift_flag=drift_flag,
                )
            else:
                decision = "SKIP_EVAL"
                reason   = f"Eval not run this round (every {EVAL_EVERY_N_ROUNDS} rounds)"

            self._print(f"  Decision: {decision} — {reason}")
            self._log("decision", {
                "round":     rnd,
                "decision":  decision,
                "reason":    reason,
                "train_r":   rl_result["train_reward_mean"],
                "kl":        rl_result["kl_divergence_mean"],
                "frozen_eval": frozen_eval_score,
            })

            if decision == "PROMOTE":
                self.checkpoint_mgr.promote(checkpoint_id)
                self._consecutive_rollbacks = 0
                self._print(f"  ✓ Checkpoint {checkpoint_id} promoted as new best.")

            elif decision == "ROLLBACK":
                rolled_back = self.checkpoint_mgr.rollback()
                self._consecutive_rollbacks += 1
                if rolled_back:
                    self._print(f"  ↩ Rolled back to: {rolled_back['checkpoint_id']}")
                    # Restore LoRA weights into the live model so generate_fix
                    # and the next GRPO round do not keep rejected adapters.
                    path = rolled_back.get("path")
                    if path and self.load_checkpoint_fn is not None:
                        try:
                            self.load_checkpoint_fn(path)
                            self._print(f"  ↩ Restored live model from: {path}")
                        except Exception as e:
                            self._print(f"  ⚠ Failed to restore adapter weights: {e}")
                            self._log("rollback_load_error", {
                                "round": rnd,
                                "path": path,
                                "error": str(e),
                            })
                    elif path and self.load_checkpoint_fn is None:
                        self._print(
                            "  ⚠ Registry rolled back but load_checkpoint_fn is None — "
                            "live model still holds rejected weights until next "
                            "run_rl_round_fn(checkpoint_path=best)."
                        )
                else:
                    self._print(f"  ↩ No previous best; retaining current checkpoint.")

            # ── PRUNE OLD CHECKPOINTS ──────────────────────────────
            self.checkpoint_mgr.prune()

            # ── RLHF RE-ANCHOR CHECK ───────────────────────────────
            self._rounds_since_anchor += 1
            if self._rounds_since_anchor >= RLHF_ANCHOR_EVERY_N_ROUNDS:
                self._trigger_rlhf_anchor(rnd)

            # End of round summary
            self.checkpoint_mgr.summary()

        self._print(f"\n{'='*60}")
        self._print(f"  RSI loop complete after round {min(rnd, self.max_rounds)}")
        self._print(f"{'='*60}\n")
        self.checkpoint_mgr.summary()

    # ------------------------------------------------------------------
    # Promotion gate (Section 8.2 of design doc)
    # ------------------------------------------------------------------
    def _promotion_decision(
        self,
        checkpoint_id: str,
        rl_result: dict,
        frozen_eval_score: float,
        scores_by_difficulty: dict,
        drift_flag: DriftFlag,
    ) -> tuple:
        """
        Returns ("PROMOTE"|"ROLLBACK"|"HOLD", reason_string).
        ALL gates must pass for PROMOTE. Any failure = ROLLBACK.
        """
        failures = []

        # Gate 1: frozen eval must have improved
        best = self.checkpoint_mgr.get_best()
        best_eval = best["frozen_eval_score"] if best else None

        if best_eval is not None:
            improvement = frozen_eval_score - best_eval
            if improvement < GATE_FROZEN_EVAL_MIN_IMPROVEMENT:
                failures.append(
                    f"Frozen eval improvement {improvement:+.4f} < required {GATE_FROZEN_EVAL_MIN_IMPROVEMENT}"
                )
        else:
            # No previous best — first round, always promote if other gates pass
            pass

        # Gate 2: KL divergence must be acceptable
        kl = rl_result["kl_divergence_mean"]
        if kl > GATE_KL_MAX:
            failures.append(f"KL divergence {kl:.4f} > ceiling {GATE_KL_MAX}")

        # Gate 3: no easy/medium regression
        for diff in ["easy", "medium"]:
            if diff in scores_by_difficulty:
                prev_scores = [
                    h.get("scores_by_difficulty", {}).get(diff)
                    for h in self._round_history[:-1]
                    if h.get("scores_by_difficulty", {}).get(diff) is not None
                ]
                if prev_scores:
                    best_prev = max(prev_scores)
                    drop      = best_prev - scores_by_difficulty[diff]
                    if drop > GATE_EASY_REGRESSION_MAX:
                        failures.append(
                            f"{diff} score dropped {drop:.4f} vs best previous {best_prev:.4f}"
                        )

        # Gate 4: no critical drift signals
        if drift_flag.has_critical():
            critical = [s for s in drift_flag.signals if s["severity"] == "critical"]
            failures.append(f"Critical drift signal(s): {[s['type'] for s in critical]}")

        # Gate 5: human sign-off (optional, for large models)
        if self.human_gate_fn is not None and not failures:
            approved = self.human_gate_fn()
            if not approved:
                failures.append("Human reviewer did not approve")

        if not failures:
            return "PROMOTE", "All gates passed"
        else:
            return "ROLLBACK", "; ".join(failures)

    # ------------------------------------------------------------------
    # Drift handling
    # ------------------------------------------------------------------
    def _handle_drift(self, drift_flag: DriftFlag, round_number: int):
        """
        React to drift signals with specific mitigations.
        Mitigations here adjust curriculum weights and log the event.
        More severe responses (RLHF correction, training halt) are handled
        via the promotion decision.
        """
        for signal in drift_flag.signals:
            stype = signal["type"]

            if stype == "REWARD_HACKING":
                # Boost KL penalty signal to Phase 2 via a flag in the log
                # (Phase 2 reads this log and adjusts β — stub until Phase 2 is ready)
                self._log("drift_response", {
                    "round": round_number,
                    "signal": stype,
                    "action": "increase_kl_penalty",
                    "instruction": "Increase KL penalty coefficient β by 0.01 in next round",
                })

            elif stype == "EASY_REGRESSION":
                # Boost easy/medium weight in curriculum immediately
                for diff in ["easy", "medium"]:
                    current = self.curriculum_mgr.get_sampling_weights()["difficulty"].get(diff, 1.0)
                    self.curriculum_mgr.override_weight("difficulty", diff, round(current * 1.5, 3))

            elif stype == "KL_DIVERGENCE":
                self._log("drift_response", {
                    "round": round_number,
                    "signal": stype,
                    "action": "reduce_learning_rate",
                    "instruction": "Reduce LR by 50% and increase KL penalty in next round",
                })

            elif stype == "STAGNATION":
                self._log("drift_response", {
                    "round": round_number,
                    "signal": stype,
                    "action": "adjust_curriculum",
                    "instruction": "Curriculum weights adjusted; consider reducing task difficulty threshold",
                })

    # ------------------------------------------------------------------
    # RLHF re-anchor (stub — Phase 4 implements the actual SFT round)
    # ------------------------------------------------------------------
    def _trigger_rlhf_anchor(self, round_number: int):
        """
        Stub for RLHF re-anchor. Called every RLHF_ANCHOR_EVERY_N_ROUNDS rounds.
        Phase 4 will implement the actual SFT pass on gold examples here.
        """
        self._print(f"\n[RLHF Anchor] Round {round_number}: "
                    f"triggering periodic RLHF re-anchor (stub — Phase 4 implements this)")
        self._log("rlhf_anchor", {
            "round": round_number,
            "status": "stub",
            "note": "Replace with actual SFT round on gold examples in Phase 4",
        })
        self._rounds_since_anchor = 0

    # ------------------------------------------------------------------
    # Phase 2 stub — replace with real function when Phase 2 is ready
    # ------------------------------------------------------------------
    def _stub_rl_round(
        self,
        round_number: int,
        task_weights: dict,
        checkpoint_path: Optional[str],
    ) -> dict:
        """
        STUB: Simulates what Phase 2's run_grpo_round() will return.

        Real Phase 2 interface:
            def run_grpo_round(round_number, task_weights, checkpoint_path) -> dict:
                Returns:
                {
                    "checkpoint_path":   str,    # path where new adapter was saved
                    "train_reward_mean": float,  # mean reward across rollouts
                    "kl_divergence_mean": float, # mean KL(policy || base)
                    "reward_variance":   float,  # reward variance within round
                    "rounds_completed":  int,    # training steps completed
                }

        The stub returns slowly-improving fake metrics with added noise
        so you can test the full controller loop without GPU.
        """
        import random
        self._print(f"  [STUB] Simulating RL round {round_number} (Phase 2 not yet wired)...")
        time.sleep(0.5)   # simulate training time

        # Simulate gradually improving but noisy training
        base_reward = min(0.3 + round_number * 0.025, 0.85)
        base_kl     = 0.02 + round_number * 0.003

        return {
            "checkpoint_path":    os.path.join(
                self.base_dir, "checkpoints", f"adapter_round_{round_number:03d}"
            ),
            "train_reward_mean":  base_reward + random.gauss(0, 0.02),
            "kl_divergence_mean": base_kl     + random.gauss(0, 0.005),
            "reward_variance":    0.08 + random.gauss(0, 0.01),
            "rounds_completed":   500,
        }

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def _print(self, msg: str):
        if self.verbose:
            print(msg)

    def _log(self, event_type: str, data: dict):
        entry = {
            "timestamp":  datetime.now(timezone.utc).isoformat(),
            "event":      event_type,
            **data
        }
        with open(self._controller_log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------------
# Quick standalone test — runs 5 stub RL rounds to verify the loop logic
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        print(f"Running stub RSI loop in: {tmpdir}")
        controller = IterationController(
            base_dir=tmpdir,
            generate_fix_fn=None,   # stub mode — frozen eval uses buggy code unchanged
            run_rl_round_fn=None,   # stub mode — fake RL round results
            max_rounds=5,
            verbose=True,
        )
        controller.run()
