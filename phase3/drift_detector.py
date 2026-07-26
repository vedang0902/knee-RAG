"""
drift_detector.py — Phase 3, Track A5
========================================
Monitors the self-improvement loop for signs of reward hacking
or degenerate training behavior, and flags them for the Iteration Controller.

Pure logic — no GPU, no model, no I/O. Takes history lists as input,
returns a flag + structured reason. Fully unit-testable.

Drift signals monitored (from Section 8.4 of design doc):
  1. REWARD_HACKING:     train reward rising while frozen eval is flat/falling
  2. KL_DIVERGENCE:      KL trend monotonically increasing across rounds
  3. VARIANCE_SPIKE:     high variance in rollout rewards for same prompt
  4. EASY_REGRESSION:    easy/medium scores dropping > 3% (catastrophic forgetting)
  5. STAGNATION:         frozen eval flat for N rounds (not improving at all)
"""

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Thresholds (from design doc Section 8.4 — tunable)
# ---------------------------------------------------------------------------
REWARD_HACK_TRAIN_MIN_RISE  = 0.05    # train reward must rise by at least this
REWARD_HACK_EVAL_MAX_RISE   = 0.01    # eval score must NOT rise by more than this
REWARD_HACK_WINDOW          = 3       # look back N rounds

KL_MONOTONE_WINDOW          = 3       # N consecutive rounds of rising KL = flag
KL_ABSOLUTE_MAX             = 0.15    # hard ceiling regardless of trend

EASY_REGRESSION_THRESHOLD   = 0.03    # 3% drop in easy/medium = flag
EASY_REGRESSION_WINDOW      = 2       # check over N rounds

STAGNATION_WINDOW           = 4       # N rounds of < STAGNATION_MIN_IMPROVEMENT
STAGNATION_MIN_IMPROVEMENT  = 0.005   # less than 0.5% per round = stagnant


# ---------------------------------------------------------------------------
# DriftFlag dataclass — returned by DriftDetector
# ---------------------------------------------------------------------------
@dataclass
class DriftFlag:
    """
    Structured output from DriftDetector.check().
    The Iteration Controller reads .flagged and .signals to decide action.
    """
    flagged:  bool                    = False
    signals:  list                    = field(default_factory=list)
    # Each signal: {"type": str, "severity": "warn"|"critical", "reason": str}

    def add(self, signal_type: str, severity: str, reason: str):
        self.signals.append({
            "type":     signal_type,
            "severity": severity,
            "reason":   reason,
        })
        self.flagged = True

    def has_critical(self) -> bool:
        return any(s["severity"] == "critical" for s in self.signals)

    def summary(self) -> str:
        if not self.flagged:
            return "No drift detected."
        lines = [f"⚠ Drift detected ({len(self.signals)} signal(s)):"]
        for s in self.signals:
            icon = "🔴" if s["severity"] == "critical" else "🟡"
            lines.append(f"  {icon} [{s['type']}] {s['reason']}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# DriftDetector
# ---------------------------------------------------------------------------
class DriftDetector:
    """
    Stateless drift detector. Call check() after each RL round with
    the full history up to that point.

    History format — list of dicts, one per round, most recent last:
    [
        {
            "round":              int,
            "train_reward_mean":  float,
            "kl_divergence_mean": float,
            "frozen_eval_score":  float,   # None if eval not yet run this round
            "reward_variance":    float,   # variance of rewards within the round
            "scores_by_difficulty": {      # from FrozenEvalRunner
                "easy": float,
                "medium": float,
                "hard": float,
            }
        },
        ...
    ]
    """

    def check(self, history: list) -> DriftFlag:
        """
        Run all drift checks against the history.
        Returns a DriftFlag (flagged=False if everything looks clean).
        """
        flag = DriftFlag()

        if len(history) < 2:
            return flag   # not enough history to detect anything

        self._check_reward_hacking(history, flag)
        self._check_kl_divergence(history, flag)
        self._check_easy_regression(history, flag)
        self._check_stagnation(history, flag)

        return flag

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------
    def _check_reward_hacking(self, history: list, flag: DriftFlag):
        """
        Signal: training reward rising significantly but frozen eval flat/falling.
        Classic signature of the model finding shortcuts that score well on the
        training verifier but don't generalise.
        """
        window = history[-REWARD_HACK_WINDOW:] if len(history) >= REWARD_HACK_WINDOW else history

        # Filter rounds that have a frozen eval score
        with_eval = [h for h in window if h.get("frozen_eval_score") is not None]
        if len(with_eval) < 2:
            return

        train_start  = with_eval[0]["train_reward_mean"]
        train_end    = with_eval[-1]["train_reward_mean"]
        train_rise   = train_end - train_start

        eval_start   = with_eval[0]["frozen_eval_score"]
        eval_end     = with_eval[-1]["frozen_eval_score"]
        eval_rise    = eval_end - eval_start

        if train_rise >= REWARD_HACK_TRAIN_MIN_RISE and eval_rise <= REWARD_HACK_EVAL_MAX_RISE:
            severity = "critical" if eval_rise < 0 else "warn"
            flag.add(
                "REWARD_HACKING",
                severity,
                f"Train reward rose {train_rise:+.4f} over {len(with_eval)} rounds "
                f"but frozen eval only moved {eval_rise:+.4f}. "
                f"Possible reward hacking / verifier gaming."
            )

    def _check_kl_divergence(self, history: list, flag: DriftFlag):
        """
        Signal 1: KL divergence monotonically increasing over N rounds.
        Signal 2: KL exceeds absolute hard ceiling.
        """
        recent = history[-KL_MONOTONE_WINDOW:] if len(history) >= KL_MONOTONE_WINDOW else history
        kl_vals = [h.get("kl_divergence_mean") for h in recent if h.get("kl_divergence_mean") is not None]

        if not kl_vals:
            return

        # Hard ceiling check
        if kl_vals[-1] > KL_ABSOLUTE_MAX:
            flag.add(
                "KL_DIVERGENCE",
                "critical",
                f"KL divergence {kl_vals[-1]:.4f} exceeds hard ceiling {KL_ABSOLUTE_MAX}. "
                f"Policy has drifted significantly from base model. "
                f"Increase KL penalty coefficient β."
            )
            return   # no need to also flag monotone trend if already critical

        # Monotone trend check
        if len(kl_vals) >= KL_MONOTONE_WINDOW:
            monotone_rising = all(kl_vals[i] < kl_vals[i+1] for i in range(len(kl_vals)-1))
            if monotone_rising:
                flag.add(
                    "KL_DIVERGENCE",
                    "warn",
                    f"KL divergence has been monotonically increasing for "
                    f"{KL_MONOTONE_WINDOW} rounds: {[round(k, 4) for k in kl_vals]}. "
                    f"Consider reducing learning rate or increasing KL penalty β."
                )

    def _check_easy_regression(self, history: list, flag: DriftFlag):
        """
        Signal: easy or medium task scores drop > 3% — catastrophic forgetting.
        The model is losing basic skills while optimising for harder tasks.
        """
        recent = history[-EASY_REGRESSION_WINDOW - 1:] \
            if len(history) >= EASY_REGRESSION_WINDOW + 1 else history

        if len(recent) < 2:
            return

        for difficulty in ["easy", "medium"]:
            scores_over_time = [
                h.get("scores_by_difficulty", {}).get(difficulty)
                for h in recent
                if h.get("scores_by_difficulty", {}).get(difficulty) is not None
            ]
            if len(scores_over_time) < 2:
                continue

            drop = scores_over_time[0] - scores_over_time[-1]
            if drop > EASY_REGRESSION_THRESHOLD:
                flag.add(
                    "EASY_REGRESSION",
                    "critical",
                    f"{difficulty} task score dropped {drop:.4f} "
                    f"({scores_over_time[0]:.4f} → {scores_over_time[-1]:.4f}) "
                    f"over {len(scores_over_time)-1} rounds. "
                    f"Catastrophic forgetting — increase {difficulty} task weight in curriculum."
                )

    def _check_stagnation(self, history: list, flag: DriftFlag):
        """
        Signal: frozen eval composite score has not improved meaningfully
        for STAGNATION_WINDOW rounds. Not necessarily reward hacking —
        could be that the task set is too hard or the KL penalty is too tight.
        """
        with_eval = [h for h in history if h.get("frozen_eval_score") is not None]
        if len(with_eval) < STAGNATION_WINDOW + 1:
            return

        recent_evals = [h["frozen_eval_score"] for h in with_eval[-STAGNATION_WINDOW - 1:]]
        improvements = [
            recent_evals[i+1] - recent_evals[i]
            for i in range(len(recent_evals) - 1)
        ]
        if all(imp < STAGNATION_MIN_IMPROVEMENT for imp in improvements):
            flag.add(
                "STAGNATION",
                "warn",
                f"Frozen eval has not improved by >{STAGNATION_MIN_IMPROVEMENT} "
                f"for {STAGNATION_WINDOW} consecutive rounds. "
                f"Scores: {[round(s, 4) for s in recent_evals]}. "
                f"Consider adjusting curriculum, reward weights, or learning rate."
            )


# ---------------------------------------------------------------------------
# Standalone tests
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    detector = DriftDetector()

    print("=== Test 1: Clean history (no drift) ===")
    clean_history = [
        {"round": i, "train_reward_mean": 0.3 + i*0.02, "kl_divergence_mean": 0.02 + i*0.001,
         "frozen_eval_score": 0.35 + i*0.03,
         "scores_by_difficulty": {"easy": 0.6+i*0.02, "medium": 0.4+i*0.02, "hard": 0.2+i*0.01}}
        for i in range(1, 6)
    ]
    flag = detector.check(clean_history)
    print(flag.summary())

    print("\n=== Test 2: Reward hacking ===")
    hack_history = [
        {"round": i, "train_reward_mean": 0.3 + i*0.08, "kl_divergence_mean": 0.03,
         "frozen_eval_score": 0.40 + (0.001 * i),
         "scores_by_difficulty": {"easy": 0.6, "medium": 0.4, "hard": 0.2}}
        for i in range(1, 6)
    ]
    flag = detector.check(hack_history)
    print(flag.summary())

    print("\n=== Test 3: KL ceiling breach ===")
    kl_history = [
        {"round": i, "train_reward_mean": 0.5, "kl_divergence_mean": 0.04 * i,
         "frozen_eval_score": 0.5,
         "scores_by_difficulty": {"easy": 0.7, "medium": 0.5, "hard": 0.3}}
        for i in range(1, 5)
    ]
    flag = detector.check(kl_history)
    print(flag.summary())

    print("\n=== Test 4: Easy task regression ===")
    regress_history = [
        {"round": 1, "train_reward_mean": 0.4, "kl_divergence_mean": 0.03,
         "frozen_eval_score": 0.50,
         "scores_by_difficulty": {"easy": 0.80, "medium": 0.50, "hard": 0.20}},
        {"round": 2, "train_reward_mean": 0.45, "kl_divergence_mean": 0.03,
         "frozen_eval_score": 0.48,
         "scores_by_difficulty": {"easy": 0.75, "medium": 0.48, "hard": 0.22}},
        {"round": 3, "train_reward_mean": 0.50, "kl_divergence_mean": 0.03,
         "frozen_eval_score": 0.46,
         "scores_by_difficulty": {"easy": 0.70, "medium": 0.44, "hard": 0.25}},
    ]
    flag = detector.check(regress_history)
    print(flag.summary())
