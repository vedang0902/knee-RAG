# Self-Improving RL System — Unified Architecture

A local LLM that learns to fix code bugs and resolve production issues, combining reinforcement learning, RLHF anchoring, and recursive self-improvement (RSI). The system exploits the fact that **code has verifiable rewards** — a fix either compiles and passes its tests, or it doesn't — so the learning signal is grounded in execution reality rather than noisy human preference.

---

## System at a Glance

```
                         ┌─────────────────────────────────────────────┐
                         │           ITERATION CONTROLLER              │
                         │              (RSI outer loop)               │
                         │                                             │
                         │   run RL round → eval → decide → curriculum │
                         └───────┬───────────────────────────┬─────────┘
                                 │                            │
                    calls each round                  reads each round
                                 │                            │
                                 ▼                            ▼
        ┌────────────────────────────────┐    ┌──────────────────────────────┐
        │      PHASE 2: GRPO ROUND        │    │   PHASE 3: CONTROL LAYER     │
        │                                 │    │                              │
        │  task bank → sampler → rollout  │    │  checkpoint manager          │
        │  → reward → GRPO step → adapter │    │  frozen eval runner          │
        │                                 │    │  curriculum manager          │
        │  returns metrics dict ──────────┼───▶│  drift detector              │
        └────────────────────────────────┘    └──────────────────────────────┘
                    │                                       │
                    │        both share ONE verifier        │
                    └───────────────┬───────────────────────┘
                                    ▼
                    ┌───────────────────────────────┐
                    │   VERIFIER  (compile + pytest) │
                    │   single source of truth       │
                    └───────────────────────────────┘
                                    │
                                    ▼ 
                    ┌───────────────────────────────┐
                    │   BASE MODEL + LoRA ADAPTER    │
                    │   Gemma E2B (frozen) + sticky  │
                    │   notes that train             │
                    └───────────────────────────────┘
```

The single most important structural rule: **the verifier that computes training rewards (Phase 2) and the verifier that computes frozen-eval scores (Phase 3) are the same code.** Phase 2 imports it from Phase 3. If they diverge, the system optimizes one thing and measures another, and every drift signal becomes meaningless.

---



## Phase Status Overview


| Phase       | What it is                                  | Status                                                            | Runs on                |
| ----------- | ------------------------------------------- | ----------------------------------------------------------------- | ---------------------- |
| **Phase 0** | Environment setup — Colab, Drive, deps, GPU | ✅ Done                                                            | Colab                  |
| **Phase 1** | Minimal end-to-end skeleton (no training)   | ✅ Done                                                            | Colab T4               |
| **Phase 2** | GRPO training round                         | ✅ Built & integration-tested (GRPO call untested — no GPU in dev) | Colab T4               |
| **Phase 3** | RSI iteration controller + control layer    | ✅ Complete & tested                                               | Local / Colab (no GPU) |
| **Phase 4** | Real mined data + model scale-up            | 🔲 Designed                                                       | AWS spot               |
| **Phase 5** | Agentic multi-file repair                   | 🔲 Designed                                                       | AWS spot + sandboxes   |


---



## The Core Loop

One RSI iteration, end to end:

```
1. Controller asks CurriculumManager for current sampling weights
2. Controller calls Phase 2's run_grpo_round(round, weights, best_checkpoint)
       │
       ├─ Sampler draws N tasks from the task bank, weighted by curriculum
       ├─ Each task → prompt → model generates fix(es)
       ├─ Reward function scores each fix via the shared verifier
       ├─ GRPO updates the LoRA adapter from those rewards
       └─ Returns {checkpoint_path, train_reward_mean, kl_divergence_mean,
                   reward_variance, rounds_completed}
3. Controller registers the checkpoint with CheckpointManager
4. Controller runs FrozenEvalRunner on the new checkpoint (held-out tasks)
5. Controller runs DriftDetector over the full round history
6. Controller decides: PROMOTE (all gates pass) or ROLLBACK (any gate fails)
7. Controller updates curriculum weights from per-category eval scores
8. Repeat until max_rounds or halt (3 consecutive rollbacks)
```

---



## Phase 0 — Environment Setup ✅

Provisions the working environment. One-time.

- Colab notebook + Google Drive mount (persistence across session death)
- Directory structure: `checkpoints/`, `logs/`, `task_bank/`
- Dependencies: `transformers`, `peft`, `accelerate`, `bitsandbytes`, `trl`, `datasets`
- GPU confirmed: Tesla T4, ~15.6 GB usable

**Key constraint discovered:** Colab has no persistent disk. All checkpoints and logs save to Drive, or they vanish when the session ends.

---



## Phase 1 — Minimal Skeleton ✅

Proves the pipeline plumbing before adding any training complexity. One task, one generation, one verification — no gradients.

**Flow:** load Gemma E2B (QLoRA) → generate a fix for one injected bug → extract code → verify with pytest → compute reward → log → save adapter checkpoint.

**Model configuration (carried forward to all later phases):**


| Setting           | Value                                               |
| ----------------- | --------------------------------------------------- |
| Base model        | Gemma 4 E2B (4.65B params)                          |
| Quantization      | QLoRA, 4-bit nf4, double quant                      |
| Compute dtype     | bfloat16                                            |
| LoRA rank / alpha | r=8 / 16                                            |
| LoRA targets      | `language_model.*` attention + MLP projections only |
| Trainable params  | ~12M of 5.1B (0.24%)                                |


**Two quirks discovered here that propagate forward:**

1. **Gemma 4 is multimodal.** Its vision/audio towers contain projection layers that PEFT rejects. LoRA must be scoped to `language_model.`* layers via a regex target, not the bare module names.
2. **Gemma 4 tokenizer.** `apply_chat_template` needs `tokenize=True, return_dict=True`, and the attention mask must be passed to `generate()` explicitly. This handling lives in `make_generate_fix_fn()` in Phase 2.

**GGUF vs HF note:** the local llama.cpp/GGUF model is inference-only — it cannot backprop. Training needs the HF-format weights. Same model, different artifact.

---



## Phase 2 — GRPO Training Round ✅

**File:** `Phase2_grpo.py` 

The training engine. Produces the function Phase 3 calls each round. Everything here supports that one entrypoint.

### Structure


| Section              | Responsibility                                         |
| -------------------- | ------------------------------------------------------ |
| §1 Seed programs     | 8 correct implementations + test suites (raw material) |
| §2 Mutations         | 14 bug-injection rules tagged easy/medium/hard         |
| §3 Task bank builder | Generates + **validates** synthetic bug_fix tasks      |
| §4 Task sampler      | Draws batches honoring curriculum weights              |
| §5 Reward function   | Wraps the shared verifier for TRL                      |
| §6 GRPO round        | `run_grpo_round()` — the Phase 3 entrypoint            |




### The validation invariant (why the task bank is trustworthy)

Every generated task must satisfy two conditions or it's discarded:

1. **The original seed passes 100% of its own tests** — a seed that fails its own tests is broken, not a task.
2. **The mutated code fails at least one test** — a mutation that leaves all tests green isn't a bug; the test suite just doesn't cover it. Keeping it would teach the model that "change nothing" earns full reward.

This caught a real case in testing: a `Stack.peek()` mutation (`items[-1]` → `items[0]`) that passed all tests because the suite only ever peeked singllle-element stacks. Discarded automatically.

### GRPO configuration (T4 defaults)


| Parameter                     | Value | Notes                                 |
| ----------------------------- | ----- | ------------------------------------- |
| `num_generations`             | 4     | GRPO group size (advantage baseline)  |
| `beta` (KL penalty)           | 0.04  | Keeps policy near base model          |
| `learning_rate`               | 1e-5  |                                       |
| `max_steps`                   | 30    | Per RSI round — small early on        |
| `per_device_train_batch_size` | 4     | Must divide `num_generations`         |
| `fp16`                        | True  | T4 has no bf16; flip to bf16 on A100+ |




### Interface contract (the one wiring point)

```python
def run_grpo_round(round_number, task_weights, checkpoint_path) -> dict:
    return {
        "checkpoint_path":    str,    # where the adapter was saved
        "train_reward_mean":  float,  # mean reward across rollouts
        "kl_divergence_mean": float,  # mean KL(policy || base)
        "reward_variance":    float,  # variance within round
        "rounds_completed":   int,    # training steps completed
    }
```

**Known risk:** TRL's `GRPOTrainer` API and its log-history metric key names shift between versions. `_extract_metrics()` resolves each metric against several candidate key names and warns loudly if it finds none, rather than silently reporting zeros.

---



## Phase 3 — RSI Iteration Controller ✅

**File:** `phase3_controller.py` (~1300 lines)

The self-improvement loop and all the machinery that decides whether the model actually got better. Rule-based, not a learned agent — every decision is deterministic given the metrics.

### Structure


| Section | Component           | Responsibility                                                 |
| ------- | ------------------- | -------------------------------------------------------------- |
| §1      | Frozen eval tasks   | 10 held-out tasks (4 easy, 4 medium, 2 hard), never trained on |
| §2      | Verifier            | compile + pytest + reward — **the shared source of truth**     |
| §3      | FrozenEvalRunner    | Runs eval set, returns per-category composite score            |
| §4      | CheckpointManager   | register / promote / rollback / prune + registry.json          |
| §5      | CurriculumManager   | Adjusts sampling weights from per-category scores              |
| §6      | DriftDetector       | 5 drift signals                                                |
| §7      | IterationController | The state machine wiring all of the above                      |




### Frozen eval — the ground-truth measurement

Frozen eval tasks are **permanently locked away from training.** The model never trains on them, never sees their rewards during learning. They answer one honest question each round: *is the model genuinely better than 5 rounds ago, or just better at gaming its own training?*

The composite score weights harder tasks more (easy ×1.0, medium ×1.5, hard ×2.0). This is Gate 1 of every promotion decision and the primary drift-detection reference.

### Promotion gates (ALL must pass)


| Gate                      | Threshold                         |
| ------------------------- | --------------------------------- |
| Frozen eval improved      | ≥ +1% vs current best             |
| KL divergence acceptable  | < 0.10                            |
| No easy/medium regression | drop ≤ 3% vs best-ever            |
| No critical drift signal  | —                                 |
| Human sign-off (optional) | only asked if nothing else failed |


Any failure → **ROLLBACK** to best checkpoint. Three consecutive rollbacks → **HALT** for manual intervention.

### Drift signals (the reward-hacking tripwires)


| Signal            | Fires when                                           | Severity               |
| ----------------- | ---------------------------------------------------- | ---------------------- |
| `REWARD_HACKING`  | train reward rising but frozen eval flat/falling     | critical if eval falls |
| `KL_DIVERGENCE`   | KL monotonically rising, or over 0.15 ceiling        | warn / critical        |
| `VARIANCE_SPIKE`  | rollout reward variance over ceiling or 2× median    | warn                   |
| `EASY_REGRESSION` | easy/medium score dropping (catastrophic forgetting) | critical               |
| `STAGNATION`      | frozen eval flat for 4 rounds                        | warn                   |


Each signal triggers a specific response — increase KL penalty β, reduce learning rate, boost easy/medium curriculum weight, increase GRPO group size, or adjust the curriculum.

### Curriculum adjustment

After each round the manager reweights task sampling: mastered categories (score ≥ 0.85) get downweighted, stagnant categories (< 0.5% improvement for 2 rounds) get upweighted. Agentic tasks stay locked at weight 0 until the composite score exceeds 0.60 and the curriculum reaches Phase 3 — preventing the model from attempting multi-step behavior before single-step repair is reliable.

### Verified behavior (integration test, real rewards + simulated model)


| Round | Train reward | Frozen eval | Decision                                                     |
| ----- | ------------ | ----------- | ------------------------------------------------------------ |
| 1     | 0.725        | 0.478       | PROMOTE (first)                                              |
| 2     | 0.788 ↑      | 0.407 ↓     | **ROLLBACK** — `REWARD_HACKING` + `EASY_REGRESSION` critical |
| 3     | 0.906        | 0.478       | ROLLBACK — improvement < 1%                                  |
| 4     | 1.000        | 0.549       | PROMOTE                                                      |


Round 2 is the proof point: training reward rose while frozen eval fell, and the divergence was caught automatically without being told what to look for.

---



## Phase 4 — Real Data + Scale 🔲

Designed, not yet built. Swaps synthetic tasks for real ones and scales the model.

**Data:** replace synthetic bug-injection with mined GitHub issue + PR + test triples (the SWE-bench structure). Multi-language — Python first, then Java (compile + Maven/Gradle + JUnit). Add a frozen-eval slice from a *different repo distribution* than training, weighted toward "no clean test available" realistic production cases.

**Model scale-up:** the architecture is model-agnostic by design. Swap Gemma E2B for a stronger base with no changes to Phases 3–4 machinery. Candidates, in order of ambition:


| Model                  | Hardware     | Realistic target                           |
| ---------------------- | ------------ | ------------------------------------------ |
| Qwen 2.5 Coder 7B      | 1× GPU       | Beats GPT-3.5 on Python bug-fixing         |
| Qwen 2.5 Coder 32B     | 1× A100 80GB | Competitive on SWE-bench Verified          |
| DeepSeek R1 (671B MoE) | 4–8× A100    | Strongest open-weight bug-fixing candidate |


**New component:** Tier-3 judge spot-checks — a larger model (Claude API or local) reviews a sample of "successful" rollouts every few rounds to catch shortcuts the automated verifier misses (test deletion, no-op patches). Batched to control cost.

**RLHF re-anchor becomes real:** the stub in Phase 3 (`_trigger_rlhf_anchor`) gets implemented as an actual SFT pass on human-curated gold fixes, fired every 10 rounds or on reward-hacking detection.

---



## Phase 5 — Agentic Repair 🔲

Designed, not yet built. The production-realistic end goal.

Single-shot (Phases 1–4) gives the model one prompt and takes one diff. Agentic mode lets the model **explore the repo, run commands, edit multiple files, run tests, and iterate** over multiple turns — closer to how a human resolves a production issue.

**What changes:**

- **Action space:** the task schema's `action_space` field flips from `single_shot` to `agentic_repair` (already reserved in the task interface).
- **Reward:** shifts from single-diff scoring to trajectory-level, with per-step shaping (did the test pass rate strictly increase this step?).
- **Sandboxing becomes mandatory:** each rollout runs in an isolated Docker container — `--network=none`, memory/CPU limits, 60s wall-clock timeout, writes confined to `/workspace`. A self-improving model running arbitrary shell in a loop is exactly the scenario that needs hard isolation.
- **The test-deletion tripwire:** the verifier must flag any modification to test files not explicitly permitted — deleting the failing test instead of fixing the bug is the classic agentic shortcut.

**Gate:** agentic tasks only enter the curriculum once single-shot frozen eval exceeds 60%. Curriculum manager enforces this automatically.

---



## Cross-Phase Interfaces (the seams)

The whole system holds together at three interface boundaries. Get these right and the phases stay independent.

### 1. The task schema (all phases speak this)

```python
{
    "task_id":           str,
    "task_type":         "bug_fix" | "greenfield" | "reasoning" | "agentic_repair",
    "language":          "python" | "java" | ...,
    "difficulty":        "easy" | "medium" | "hard" | "production",
    "action_space":      "single_shot" | "agentic",
    "source":            "synthetic_inject" | "mined_pr" | "benchmark" | "generated",
    "frozen_eval":       bool,        # True = never used for training
    "issue_description": str,
    "buggy_code":        str,
    "test_code":         str,
}
```



### 2. The RL round contract (Phase 2 ↔ Phase 3)

`run_grpo_round(round_number, task_weights, checkpoint_path)` → metrics dict. This is the *only* wiring point between the training engine and the controller. Swap the training implementation freely as long as it honors this signature.

### 3. The shared verifier (Phase 2 imports from Phase 3)

`_verify(fixed_code, task)` → `{compiles, tests_passed, tests_total, test_pass_rate, reward, ...}`. One implementation, imported — never copied. This is what keeps training reward and eval score measuring the same thing.

### 4. The prompt format (must be byte-identical)

`build_prompt()` in Phase 2 and `FrozenEvalRunner._build_prompt()` in Phase 3 must produce identical strings — verified equal in testing. Train on one format, eval on another, and the numbers lie.

---



## File Map

```
phase0/  (Colab notebook cells)         — environment, Drive, deps
self_improving_rl_phase0.ipynb          — Phase 1 skeleton (end-to-end, no training)
phase2_grpo.py                          — Phase 2 GRPO round + task bank + sampler + reward
phase3_controller.py                    — Phase 3 controller + eval + checkpoints + drift
SelfImproving_RL_Design.docx            — original full design document
ARCHITECTURE.md                         — this file
```

---



## Team Split & Dependencies

- **Phase 2** (one person): the GRPO round. Depends on Phase 3's verifier (import) and the task schema. Delivers `run_grpo_round`.
- **Phase 3** (two people): the controller and control layer. Fully built and tested independently of Phase 2 via a stub RL round.

The stub is the key to parallel work: Phase 3 was developed and tested end-to-end against a fake RL round (`_stub_rl_round`) before Phase 2 existed. When Phase 2 was ready, it slotted in at exactly one line — `run_rl_round_fn=make_grpo_round_fn(...)` — and the integration test confirmed the seam holds.

---



## The Honest Ambition

This system will not beat a frontier model on general benchmarks — that's a pretraining problem, not a fine-tuning one, and no amount of RSI closes a pretraining gap. What it *can* do, on its specific domain of production bug-fixing, is:

- Beat GPT-3.5-class models on Python bug-fixing after Phase 2–3
- Become competitive with GPT-4o-mini / show up meaningfully on SWE-bench after Phase 4
- Accumulate knowledge of a specific codebase's failure patterns that no general model ever sees
- Run locally, at no API cost, improving continuously and *measurably*

That last word is the point. Frozen eval, per-category tracking, checkpoint history, drift detection — the system doesn't just improve, it proves it improved. That's the difference between a research result and a hunch.