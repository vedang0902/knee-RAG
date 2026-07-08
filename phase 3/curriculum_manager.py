"""
curriculum_manager.py — Phase 3, Track A4
==========================================
Manages task sampling weights for the RL training loop.
Adjusts which categories of tasks the model trains on based on
per-category frozen eval scores — harder categories get more weight
when the model is underperforming there; easy categories are
downweighted once the model has mastered them.

Pure logic — no GPU, no model, no I/O. Fully testable in isolation.

Curriculum phases (from Section 4.3 of design doc):
  Phase 1 (bootstrap):    90% synthetic injection, 10% benchmark
  Phase 2 (intermediate): 50% mined real, 30% synthetic, 20% benchmark
  Phase 3 (production):   70% mined real, 20% agentic, 10% benchmark

This module handles difficulty and category weighting within each phase.
"""

import json
import os
from typing import Optional


# ---------------------------------------------------------------------------
# Default sampling weights — these are multipliers, not probabilities.
# Normalized to sum=1 by the sampler when drawing tasks.
# ---------------------------------------------------------------------------
DEFAULT_DIFFICULTY_WEIGHTS = {
    "easy":   1.0,
    "medium": 1.5,
    "hard":   2.0,
}

DEFAULT_CATEGORY_WEIGHTS = {
    "bug_fix":       1.0,
    "greenfield":    0.5,   # lower priority for now — bug_fix is the end goal
    "reasoning":     0.5,
    "agentic_repair": 0.0,  # off until Phase 5 gate is met
}

DEFAULT_SOURCE_WEIGHTS = {
    "synthetic_inject": 1.0,
    "mined_pr":         0.0,  # off until Phase 4 data is available
    "benchmark":        0.2,
    "generated":        0.3,
}

# Thresholds that trigger weight adjustments
STAGNATION_THRESHOLD  = 0.005   # < 0.5% improvement = stagnant
MASTERY_THRESHOLD     = 0.85    # > 85% score = mastered → downweight
STAGNATION_ROUNDS     = 2       # how many consecutive rounds before acting
STAGNATION_MULTIPLIER = 1.5     # boost weight by this factor on stagnation
MASTERY_MULTIPLIER    = 0.5     # reduce weight by this factor on mastery


# ---------------------------------------------------------------------------
# CurriculumManager
# ---------------------------------------------------------------------------
class CurriculumManager:
    """
    Tracks per-category eval scores over rounds and adjusts sampling weights.

    State is persisted to a JSON file so it survives Colab session restarts.

    Usage:
        cm = CurriculumManager(state_path="/content/drive/.../curriculum_state.json")

        # After each frozen eval round:
        cm.record_eval(round_number=3, eval_results=frozen_eval_results_dict)
        weights = cm.get_sampling_weights()
        # Pass weights to Phase 2's task sampler
    """

    def __init__(self, state_path: Optional[str] = None):
        """
        Args:
            state_path: path to persist curriculum state (JSON).
                        If None, state is in-memory only (lost on restart).
        """
        self.state_path = state_path
        self._state     = self._load_state()

    # ------------------------------------------------------------------
    # State I/O
    # ------------------------------------------------------------------
    def _initial_state(self) -> dict:
        return {
            "current_phase":       1,
            "round_history":       [],   # list of {round, scores_by_difficulty}
            "difficulty_weights":  dict(DEFAULT_DIFFICULTY_WEIGHTS),
            "category_weights":    dict(DEFAULT_CATEGORY_WEIGHTS),
            "source_weights":      dict(DEFAULT_SOURCE_WEIGHTS),
            "stagnant_counts":     {d: 0 for d in DEFAULT_DIFFICULTY_WEIGHTS},
            "adjustments_log":     [],
        }

    def _load_state(self) -> dict:
        if self.state_path and os.path.exists(self.state_path):
            with open(self.state_path, "r") as f:
                return json.load(f)
        return self._initial_state()

    def _save_state(self):
        if self.state_path:
            os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
            with open(self.state_path, "w") as f:
                json.dump(self._state, f, indent=2)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def record_eval(self, round_number: int, eval_results: dict):
        """
        Record frozen eval results for this round and update weights.

        Args:
            round_number:  RL round index (1-based)
            eval_results:  dict from FrozenEvalRunner.run() — must contain
                           'by_difficulty' with per-difficulty scores
        """
        scores = {
            diff: data["score"]
            for diff, data in eval_results.get("by_difficulty", {}).items()
        }

        self._state["round_history"].append({
            "round":               round_number,
            "scores_by_difficulty": scores,
            "composite":           eval_results.get("composite_score", 0.0),
        })

        self._update_difficulty_weights(round_number, scores)
        self._check_phase_transition(scores)
        self._save_state()

        print(f"[CurriculumManager] Round {round_number} recorded. "
              f"Phase={self._state['current_phase']} | "
              f"Weights={self._formatted_weights()}")

    def get_sampling_weights(self) -> dict:
        """
        Return current sampling weights for Phase 2's task sampler.
        All weights are raw multipliers — normalize before sampling.

        Returns:
            {
                "difficulty": {"easy": float, "medium": float, "hard": float},
                "category":   {"bug_fix": float, ...},
                "source":     {"synthetic_inject": float, ...},
            }
        """
        return {
            "difficulty": dict(self._state["difficulty_weights"]),
            "category":   dict(self._state["category_weights"]),
            "source":     dict(self._state["source_weights"]),
        }

    def get_phase(self) -> int:
        return self._state["current_phase"]

    def advance_phase(self, to_phase: int):
        """
        Manually advance to a curriculum phase. Called by the controller
        when phase transition criteria are met.

        Phase 1 → 2: unlock mined_pr source (Phase 4 data available)
        Phase 2 → 3: unlock agentic_repair category (Phase 5 gate met)
        """
        if to_phase == 2:
            self._state["source_weights"]["mined_pr"]       = 1.0
            self._state["source_weights"]["synthetic_inject"] = 0.6
            self._state["source_weights"]["benchmark"]      = 0.3
            self._log_adjustment("phase_transition", "Advancing to Phase 2: unlocked mined_pr source")

        elif to_phase == 3:
            self._state["source_weights"]["mined_pr"]       = 1.5
            self._state["category_weights"]["agentic_repair"] = 0.8
            self._log_adjustment("phase_transition", "Advancing to Phase 3: unlocked agentic_repair")

        self._state["current_phase"] = to_phase
        self._save_state()
        print(f"[CurriculumManager] Advanced to Phase {to_phase}")

    def override_weight(self, weight_type: str, key: str, value: float):
        """
        Manual override for a specific weight. Used by the controller
        when drift detection triggers an adjustment.

        Args:
            weight_type: 'difficulty', 'category', or 'source'
            key:         the specific key to override
            value:       the new weight value
        """
        weight_map = {
            "difficulty": "difficulty_weights",
            "category":   "category_weights",
            "source":     "source_weights",
        }
        if weight_type not in weight_map:
            raise ValueError(f"Unknown weight_type: {weight_type}")

        self._state[weight_map[weight_type]][key] = value
        self._log_adjustment("manual_override", f"{weight_type}[{key}] = {value}")
        self._save_state()

    def summary(self):
        """Print current curriculum state."""
        print(f"\n{'─'*55}")
        print(f"  Curriculum State  (Phase {self._state['current_phase']})")
        print(f"{'─'*55}")
        print(f"  Rounds recorded: {len(self._state['round_history'])}")
        print(f"  Difficulty weights: {self._state['difficulty_weights']}")
        print(f"  Category weights:   {self._state['category_weights']}")
        print(f"  Source weights:     {self._state['source_weights']}")
        if self._state["round_history"]:
            latest = self._state["round_history"][-1]
            print(f"  Latest scores:      {latest['scores_by_difficulty']}")
        print(f"{'─'*55}\n")

    # ------------------------------------------------------------------
    # Internal weight adjustment logic
    # ------------------------------------------------------------------
    def _update_difficulty_weights(self, round_number: int, scores: dict):
        """
        Adjust difficulty weights based on performance trends.
        Rules from Section 8.3 of design doc:
          - Stagnant category (< STAGNATION_THRESHOLD improvement for N rounds):
            boost weight by STAGNATION_MULTIPLIER
          - Mastered category (score > MASTERY_THRESHOLD):
            reduce weight by MASTERY_MULTIPLIER
        """
        history = self._state["round_history"]

        for diff, score in scores.items():
            if diff not in self._state["difficulty_weights"]:
                continue

            # Mastery check
            if score >= MASTERY_THRESHOLD:
                current = self._state["difficulty_weights"][diff]
                new_w   = max(0.1, current * MASTERY_MULTIPLIER)
                if new_w != current:
                    self._state["difficulty_weights"][diff] = round(new_w, 3)
                    self._log_adjustment(
                        "mastery",
                        f"{diff}: score={score:.4f} >= {MASTERY_THRESHOLD} → weight {current:.3f} → {new_w:.3f}"
                    )
                self._state["stagnant_counts"][diff] = 0
                continue

            # Stagnation check — need at least STAGNATION_ROUNDS history
            if len(history) >= STAGNATION_ROUNDS + 1:
                prev_scores = [
                    h["scores_by_difficulty"].get(diff, 0.0)
                    for h in history[-(STAGNATION_ROUNDS + 1):-1]
                ]
                if prev_scores:
                    avg_prev = sum(prev_scores) / len(prev_scores)
                    improvement = score - avg_prev

                    if improvement < STAGNATION_THRESHOLD:
                        self._state["stagnant_counts"][diff] = \
                            self._state["stagnant_counts"].get(diff, 0) + 1
                    else:
                        self._state["stagnant_counts"][diff] = 0

                    if self._state["stagnant_counts"].get(diff, 0) >= STAGNATION_ROUNDS:
                        current = self._state["difficulty_weights"][diff]
                        new_w   = round(current * STAGNATION_MULTIPLIER, 3)
                        self._state["difficulty_weights"][diff] = new_w
                        self._state["stagnant_counts"][diff]    = 0
                        self._log_adjustment(
                            "stagnation",
                            f"{diff}: improvement={improvement:.4f} < {STAGNATION_THRESHOLD} "
                            f"for {STAGNATION_ROUNDS} rounds → weight {current:.3f} → {new_w:.3f}"
                        )

    def _check_phase_transition(self, scores: dict):
        """
        Automatically gate agentic tasks when single-shot performance
        exceeds 60% overall (design doc Section 5, Phase 5 gate).
        Does NOT advance curriculum phases — that's the controller's job.
        Just unlocks the agentic weight from 0.0.
        """
        history = self._state["round_history"]
        if not history:
            return

        composite = history[-1].get("composite", 0.0)
        if (composite > 0.60
                and self._state["category_weights"].get("agentic_repair", 0.0) == 0.0
                and self._state["current_phase"] >= 3):
            self._state["category_weights"]["agentic_repair"] = 0.3
            self._log_adjustment(
                "agentic_unlock",
                f"Composite score {composite:.4f} > 0.60 → agentic_repair unlocked"
            )

    def _log_adjustment(self, adjustment_type: str, reason: str):
        self._state["adjustments_log"].append({
            "type":   adjustment_type,
            "reason": reason,
        })
        print(f"[CurriculumManager] [{adjustment_type}] {reason}")

    def _formatted_weights(self) -> str:
        dw = self._state["difficulty_weights"]
        return str({k: round(v, 3) for k, v in dw.items()})


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cm = CurriculumManager(state_path=None)   # in-memory only

    # Simulate 5 rounds of eval results
    for rnd in range(1, 6):
        fake_results = {
            "composite_score": 0.40 + rnd * 0.05,
            "by_difficulty": {
                "easy":   {"score": 0.80 + rnd * 0.03, "tasks_run": 4, "tasks_passed": 3},
                "medium": {"score": 0.40 + rnd * 0.02, "tasks_run": 4, "tasks_passed": 2},
                "hard":   {"score": 0.10 + rnd * 0.01, "tasks_run": 2, "tasks_passed": 0},
            }
        }
        cm.record_eval(round_number=rnd, eval_results=fake_results)

    cm.summary()
    print("Sampling weights:", cm.get_sampling_weights())
