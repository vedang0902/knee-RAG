"""
checkpoint_manager.py — Phase 3, Track A1
==========================================
Manages LoRA adapter checkpoints saved to Google Drive (or any local path).
Tracks checkpoint history with metadata so the Iteration Controller can
promote, rollback, and prune old checkpoints.

Interface contract with Phase 2:
  - Phase 2 saves an adapter checkpoint to a path and calls register()
  - Phase 2 provides: round_number, train_reward_mean, kl_divergence_mean
  - This module owns the checkpoint registry (checkpoints/registry.json)

No GPU required. Runs locally or on Colab (Drive-backed paths work the same).
"""

import json
import os
import shutil
from datetime import datetime, timezone
from typing import Optional


# ---------------------------------------------------------------------------
# Constants — override by passing base_dir to CheckpointManager.__init__
# ---------------------------------------------------------------------------
DEFAULT_BASE_DIR = "/content/drive/MyDrive/self_improving_rl"
REGISTRY_FILE    = "checkpoints/registry.json"
MAX_CHECKPOINTS  = 5   # keep last N + best-ever; older ones are pruned


# ---------------------------------------------------------------------------
# CheckpointManager
# ---------------------------------------------------------------------------
class CheckpointManager:
    """
    Owns the checkpoint registry and handles save / load / rollback / prune.

    Registry schema (checkpoints/registry.json):
    {
        "best_checkpoint_id": "round_003",
        "current_checkpoint_id": "round_005",
        "history": [
            {
                "checkpoint_id": "round_001",
                "path": ".../checkpoints/adapter_round_001",
                "round_number": 1,
                "train_reward_mean": 0.42,
                "kl_divergence_mean": 0.031,
                "frozen_eval_score": null,   <- filled in by controller after eval
                "promoted": false,
                "timestamp": "2025-01-01T00:00:00+00:00"
            },
            ...
        ]
    }
    """

    def __init__(self, base_dir: str = DEFAULT_BASE_DIR):
        self.base_dir      = base_dir
        self.registry_path = os.path.join(base_dir, REGISTRY_FILE)
        self.checkpoints_dir = os.path.join(base_dir, "checkpoints")
        os.makedirs(self.checkpoints_dir, exist_ok=True)
        self._registry = self._load_registry()

    # ------------------------------------------------------------------
    # Registry I/O
    # ------------------------------------------------------------------
    def _load_registry(self) -> dict:
        if os.path.exists(self.registry_path):
            with open(self.registry_path, "r") as f:
                return json.load(f)
        return {
            "best_checkpoint_id": None,
            "current_checkpoint_id": None,
            "history": [],
        }

    def _save_registry(self):
        with open(self.registry_path, "w") as f:
            json.dump(self._registry, f, indent=2)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def register(
        self,
        round_number: int,
        checkpoint_path: str,
        train_reward_mean: float,
        kl_divergence_mean: float,
    ) -> str:
        """
        Called by Phase 2 after saving an adapter checkpoint.
        Returns the checkpoint_id assigned to this round.

        Args:
            round_number:        RL round index (1-based)
            checkpoint_path:     absolute path where Phase 2 saved the adapter
            train_reward_mean:   mean reward across all rollouts this round
            kl_divergence_mean:  mean KL(policy || base) across rollouts
        """
        checkpoint_id = f"round_{round_number:03d}"
        entry = {
            "checkpoint_id":      checkpoint_id,
            "path":               checkpoint_path,
            "round_number":       round_number,
            "train_reward_mean":  train_reward_mean,
            "kl_divergence_mean": kl_divergence_mean,
            "frozen_eval_score":  None,   # filled in by controller after eval
            "promoted":           False,
            "timestamp":          datetime.now(timezone.utc).isoformat(),
        }
        self._registry["history"].append(entry)
        self._registry["current_checkpoint_id"] = checkpoint_id
        self._save_registry()
        print(f"[CheckpointManager] Registered {checkpoint_id} | "
              f"train_reward={train_reward_mean:.4f} | kl={kl_divergence_mean:.4f}")
        return checkpoint_id

    def update_frozen_eval_score(self, checkpoint_id: str, score: float):
        """
        Called by the Iteration Controller after running FrozenEvalRunner.
        Stores the frozen eval composite score against this checkpoint.
        """
        entry = self._get_entry(checkpoint_id)
        if entry is None:
            raise ValueError(f"Unknown checkpoint_id: {checkpoint_id}")
        entry["frozen_eval_score"] = score
        self._save_registry()
        print(f"[CheckpointManager] Updated {checkpoint_id} frozen_eval_score={score:.4f}")

    def promote(self, checkpoint_id: str):
        """
        Mark a checkpoint as the new best. Called by controller when all
        promotion gates pass.
        """
        entry = self._get_entry(checkpoint_id)
        if entry is None:
            raise ValueError(f"Unknown checkpoint_id: {checkpoint_id}")
        entry["promoted"] = True
        self._registry["best_checkpoint_id"] = checkpoint_id
        self._save_registry()
        print(f"[CheckpointManager] ✓ Promoted {checkpoint_id} as new best")

    def rollback(self) -> Optional[dict]:
        """
        Return the most recently promoted (best) checkpoint entry,
        or None if no checkpoint has ever been promoted.
        Called by controller when promotion gates fail.
        """
        best_id = self._registry["best_checkpoint_id"]
        if best_id is None:
            print("[CheckpointManager] Rollback requested but no best checkpoint exists yet.")
            return None
        entry = self._get_entry(best_id)
        self._registry["current_checkpoint_id"] = best_id
        self._save_registry()
        print(f"[CheckpointManager] ↩ Rolled back to best: {best_id}")
        return entry

    def get_best(self) -> Optional[dict]:
        """Return the current best checkpoint entry, or None."""
        best_id = self._registry["best_checkpoint_id"]
        return self._get_entry(best_id) if best_id else None

    def get_current(self) -> Optional[dict]:
        """Return the most recently registered checkpoint entry."""
        current_id = self._registry["current_checkpoint_id"]
        return self._get_entry(current_id) if current_id else None

    def get_history(self) -> list:
        """Return full checkpoint history list (most recent last)."""
        return list(self._registry["history"])

    def prune(self, keep: int = MAX_CHECKPOINTS):
        """
        Delete adapter files for old checkpoints beyond `keep` most recent,
        unless they are the best checkpoint (which is always retained).
        Registry entries are kept (for audit trail) but paths are nulled.
        """
        best_id  = self._registry["best_checkpoint_id"]
        history  = self._registry["history"]
        to_prune = history[:-keep] if len(history) > keep else []

        for entry in to_prune:
            if entry["checkpoint_id"] == best_id:
                continue   # never prune the best checkpoint
            path = entry.get("path")
            if path and os.path.exists(path):
                shutil.rmtree(path)
                print(f"[CheckpointManager] Pruned files for {entry['checkpoint_id']}")
            entry["path"] = None   # null out in registry; entry itself stays

        self._save_registry()

    def summary(self):
        """Print a human-readable summary of all checkpoints."""
        print(f"\n{'─'*60}")
        print(f"  Checkpoint Registry Summary")
        print(f"  Base dir:   {self.base_dir}")
        print(f"  Best:       {self._registry['best_checkpoint_id']}")
        print(f"  Current:    {self._registry['current_checkpoint_id']}")
        print(f"{'─'*60}")
        print(f"  {'ID':<14} {'Train R':>8} {'KL':>8} {'FrozenEval':>11} {'Promoted':>9}")
        print(f"{'─'*60}")
        for e in self._registry["history"]:
            fe = f"{e['frozen_eval_score']:.4f}" if e["frozen_eval_score"] is not None else "     —"
            print(f"  {e['checkpoint_id']:<14} "
                  f"{e['train_reward_mean']:>8.4f} "
                  f"{e['kl_divergence_mean']:>8.4f} "
                  f"{fe:>11} "
                  f"{'✓' if e['promoted'] else '':>9}")
        print(f"{'─'*60}\n")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _get_entry(self, checkpoint_id: str) -> Optional[dict]:
        for entry in self._registry["history"]:
            if entry["checkpoint_id"] == checkpoint_id:
                return entry
        return None
