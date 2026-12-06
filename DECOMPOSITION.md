# DECOMPOSITION — the task in named parts, before any code

## 1. The subproblems

The task is broken into six named subproblems with strict boundaries:

1. **S1 — Shop Specification and Dynamics:** Defines the synthetic inventory shop (prices, costs, capacity, demand distribution, optional fixed delivery fee K) and exposes two interfaces: a step-by-step stochastic simulator for sample-based routes and the exact transition/reward tables (P, R) for model-based planning and scoring.
2. **S2 — Order-Up-To Sweep:** Searches the restricted family of deterministic "order up to S" policies (for S from 0 to C) by estimating each level's discounted return via Monte Carlo rollouts in the simulator and selecting the level with the highest sample mean.
3. **S3 — Value Iteration:** Computes the exact optimal policy for the infinite-horizon discounted MDP by repeatedly applying the Bellman optimality backup over the full (P, R) tables until the state-value vector V converges within a tolerance.
4. **S4 — Tabular Q-Learning:** Learns an action-value table Q(s, a) directly from simulated daily transitions without access to P or R, using ε-greedy exploration and a decaying per-pair step size, then extracts a greedy policy.
5. **S5 — Unified Exact Evaluation and Comparison:** Evaluates any produced policy under a single noise-free scoring rule (exact infinite-horizon expected discounted return from the starting stock), computes regret relative to the Value Iteration optimum, and aggregates statistics (mean, standard deviation, min, max, sample/backup counts) across shared random seeds.
6. **S6 — Condition Perturbation, Budget Analysis, and Justification:** Re-runs S2–S5 under a non-zero delivery fee (K > 0) and matched day budgets (1,000 to 100,000 days), records the measurements to `results.json`, and synthesizes a written recommendation in `JUSTIFICATION.md`.

**Completeness and non-overlap:** A reader can verify completeness by mapping every clause of the task statement to exactly one subproblem: defining the shop (S1), obtaining policies via the three routes (S2, S3, S4), scoring and comparing under one rule (S5), and testing a changed condition plus recommending a route (S6). No two subproblems overlap: S1 never optimizes a policy, S2–S4 never evaluate policies with the exact scoring rule, S5 never modifies how a route learns, and S6 only orchestrates parameter sweeps and interpretation.

**Why this granularity (and not smaller):** The three policy-generation routes (S2, S3, S4) could be merged into one "Policy Finder" block, but keeping them separate is essential because they operate under fundamentally different information boundaries (simulator-only vs. full model vs. experience-only). Similarly, S5 is kept separate from S2–S4 so that the scoring rule is guaranteed to be identical and independent of how each policy was produced.

---

## 2. Inputs, outputs and data flow

| Subproblem | Inputs (name, type, shape) | Outputs (name, type, shape) | Error / Invalid-Result Handling |
| :--- | :--- | :--- | :--- |
| **S1 — Shop Specification & Dynamics** | `params`: `ShopParams` (capacity C, prices, costs, `demand_probs` of shape (D,), `order_fixed_cost` K >= 0). | `mask`: `bool` array (C+1, C+1); `P`: `float` array (C+1, C+1, C+1); `R`: `float` array (C+1, C+1); `InventoryEnv` simulator instance. | Validates non-negative costs, C >= 1, valid `start_stock`, and sum(`demand_probs`) = 1 (raises `ValueError`). Simulator rejects illegal orders a > C - s or calls before `reset()`. |
| **S2 — Order-Up-To Sweep** | `params`, `gamma` (`float` in [0, 1)), `n_episodes` (`int` >= 2), `seed` (`int`). | `policy`: `TablePolicy` with `probs` of shape (C+1, C+1); `env_steps` (`int`), `backups=0`, `seconds` (`float`). | Rejects `n_episodes < 2` (cannot compute standard error). Only constructs legal order-up-to policies; if two levels tie, selects the first/smaller level deterministically. |
| **S3 — Value Iteration** | `P` (C+1, C+1, C+1), `R` (C+1, C+1), `mask` (C+1, C+1), `gamma` in [0, 1), `tol` (`float`), `max_sweeps` (`int`). | `policy`: `TablePolicy` (C+1, C+1); `env_steps=0`, `backups` (`int`), `seconds` (`float`). | Validates `backup` output shape and finiteness on legal actions (`ValueError`). Masks illegal actions to `-inf` so they are never selected. Raises `RuntimeError` if max |V_new(s) - V(s)| >= `tol` after `max_sweeps`. |
| **S4 — Tabular Q-Learning** | `InventoryEnv`, `mask` (C+1, C+1), `gamma` in [0, 1), `n_steps` (`int`), `seed` (`int`), `alpha`, `alpha_half_life`, `epsilon` (`float`). | `policy`: `TablePolicy` (C+1, C+1); `env_steps=n_steps`, `backups=n_steps`, `seconds` (`float`). | Initializes illegal entries of Q to `-inf` and restricts ε-greedy choice and greedy extraction to `mask[s]`. Rejects gamma >= 1 or non-positive `alpha_half_life`. On episode truncation, bootstraps from `next_state` rather than zeroing future value. |
| **S5 — Unified Evaluation & Comparison** | `params`, `gamma`, policies from S2–S4, `seeds` (`tuple[int, ...]`, len >= 2). | `Comparison` object: exact `score` (`float`, tenge), `regret` (`float`), summary table across seeds (`score_mean`, `score_sd`, `min`, `max`, `regret_mean`, costs). | Rejects gamma >= 1 (infinite-horizon linear system (I - γ P_π) V = R_π requires γ < 1) and len(`seeds`) < 2. `TablePolicy` constructor rejects any policy putting probability on illegal actions or rows not summing to 1. |
| **S6 — Perturbation, Budget & Justification** | Baseline `Comparison`, delivery fee K > 0, day budgets list (1,000 to 100,000), `seeds`. | `results.json` (structured metrics), `JUSTIFICATION.md` (written recommendation and AI-use declaration). | Verifies all required sections/numbers are present before exporting `results.json` (reports missing items). |

### Data flow

```text
[S1: ShopParams] ──► (P, R, mask) ──────────────────────► [S3: Value Iteration] ──┐
       │                                                                          │
       ├──► (InventoryEnv) ─────────────────────────────► [S2: Order-Up-To Sweep] ├──► [S5: Exact Scoring & Comparison] ──► [S6: Perturbation (K>0, budgets) -> results.json & JUSTIFICATION.md]
       │                                                                          │
       └──► (InventoryEnv, mask) ───────────────────────► [S4: Q-Learning] ───────┘
