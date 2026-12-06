# JUSTIFICATION — which route, and why

## 1. What was held identical

In this lab, the environment (`ShopParams`, `InventoryEnv`, `transition_model`), the exact evaluator (`exact_value`, `score_policy`), and the comparison drivers (`run_order_up_to_sweep`, `run_value_iteration`, `run_q_learning`, `compare_strategies`) were supplied in the first cell (`lab07_core.py`) and left unchanged. I wrote the three core algorithmic functions in Part 2:

- `bellman_backup` (Part 2a): computes the one-step Bellman lookahead `q[s, a] = R[s, a] + gamma * sum_{s'} P[a, s, s'] * v[s']` using `np.einsum`.
- `epsilon_greedy` (Part 2b): selects a uniformly random legal order with probability epsilon and the greedy legal order otherwise, respecting `mask[state]`.
- `q_update` (Part 2b): updates `q[state, action]` in place using the temporal-difference target `reward + gamma * max_{a' in legal(next_state)} Q[next_state, a']`.

Both self-checks passed without error: `check_bellman_backup` ("all three tests passed") verified the `v = 0` case, the constant `v = 1000` shift, and a non-uniform `v` against `day_outcome`, while `check_q_learning` ("all tests passed") verified greedy selection, legal random exploration, the 0.2 exploration rate, and a single in-place TD update. These unit tests verify local mathematical correctness and legality masking, but they do not test long-horizon convergence, hyperparameter sensitivity, or performance across different shop regimes; those are tested by the full runs in Parts 3 and 4.

Across all three routes, the following conditions were held strictly identical (visible in Parts 1, 3, and 4b):

- **The shop:** `capacity = 10`, `price = 500`, `unit_cost = 300`, `holding_cost = 40`, `shortage_cost = 100`, `demand_probs = (0.10, 0.20, 0.25, 0.20, 0.12, 0.08, 0.05)` (mean demand 2.48 units/day), `start_stock = 5`, `horizon = 100`, and `order_fixed_cost = 0` in Part 3 or `order_fixed_cost = 100` in Parts 4b–4c.
- **The discount factor:** `GAMMA = 0.95`.
- **The scoring rule:** `score_policy(params, policy, GAMMA)`, which computes the exact expected discounted return from `start_stock = 5` in an endless shop (`horizon = None`). Because it is exact, there is zero evaluation noise in the reported scores.
- **The random seeds:** `SEEDS = tuple(range(10))` (10 seeds) passed to `compare_strategies` for both stochastic routes (sweep and Q-learning).

What was *not* identical was the type and amount of experience used by each route in Parts 3 and 4b: value iteration used 0 environment steps (reading `P` and `R` directly for 25,476 backups at K = 0 and 25,146 backups at K = 100), the order-up-to sweep used 33,000 simulated days (30 episodes of 100 days across 11 levels, 0 backups), and Q-learning used 100,000 environment days (100,000 backups). Part 4c explicitly equalized the day budget between the sweep and Q-learning (except at 1,000 days, where the sweep's minimum of 2 episodes per level required 2,200 days).

## 2. Why each route behaves as it does

**Value iteration (dynamic programming via Bellman optimality backups):**
Value iteration applies the Bellman optimality operator to the exact transition probabilities `P` and expected rewards `R`. Because `gamma = 0.95 < 1`, the Bellman operator is a contraction mapping in the max-norm, guaranteeing convergence to the unique optimal value function and an optimal deterministic policy. My runs confirmed this: value iteration achieved 0.0 regret in 0.03 s (386 sweeps, 25,476 backups) at K = 0 (`order up to 4 when stock <= 3`, 8,460.2 tenge) and in 0.02 s (25,146 backups) at K = 100 (`order up to 5 when stock <= 2`, 7,123.3 tenge).
*Where it stops applying:* Value iteration requires a complete, accurate model (`P` and `R`) and a small, enumerable state-action space. If the demand distribution is unknown or shifts over time, or if the shop scales to many products and delivery lead times (causing the state space to explode exponentially), exact tabular value iteration can no longer be run.

**Order-up-to sweep (Monte Carlo policy search over a restricted policy family):**
The sweep evaluates only the 11 deterministic order-up-to-S policies by averaging simulated episode returns. By the law of large numbers, it reliably identifies the best policy *within* that 11-policy family using relatively few days. My runs confirmed both its strength and its flaw: at K = 0, the true optimum (`order up to 4 when stock <= 3`) belongs to the order-up-to family, so the sweep achieved 0.0 regret across all 10 seeds (sd 0.0, 33,000 days). At K = 100, however, the fixed delivery fee makes small top-up orders unprofitable and shifts the true optimum to an `(s, S)` policy (`order up to 5 when stock <= 2`). Because the sweep cannot represent policies where `reorder_point < target_level - 1`, it locked onto level 4 and suffered a permanent structural regret of 352.1 tenge across all 10 seeds.
*Where it stops applying:* Whenever the environment's true optimal policy falls outside the assumed policy class (such as `K > 0`, batch-size constraints, or non-stationary demand), no amount of extra simulation can eliminate the structural bias.

**Q-learning (model-free temporal-difference control):**
Q-learning estimates the optimal action-value function `Q(s, a)` directly from sampled transitions without knowing `P` or `R`, using epsilon-greedy exploration (`epsilon = 0.2`) and a per-pair decaying step size (`alpha = 0.5`, `alpha_half_life = 50.0`). Because it learns a full table over all 66 legal `(state, action)` pairs, it has no structural bias and can represent arbitrary deterministic policies, including `(s, S)` rules. My runs confirmed this: at K = 100 with 100,000 days, Q-learning beat the sweep by 270.3 tenge on average (regret 81.8 vs. 352.1), and even its worst seed (6,827.3 tenge) beat the sweep (6,771.2 tenge). However, because it learns from noisy single-day samples rather than expected backups, it is sample-hungry and noisy: at K = 0 it still had 39.2 tenge mean regret (sd 41.5) after 100,000 days, and at K = 100 with 1,000 days its mean regret was 844.1 tenge (sd 339.8).
*Where it stops applying:* When interaction days are scarce or expensive (for example, under 3,000 real-world days in this shop), or when the state-action space is too large to visit every pair enough times for tabular convergence, tabular Q-learning becomes too slow and unreliable.

## 3. What was measured

All measurements are reproducible from the submitted notebook and `results.json` under `GAMMA = 0.95`, `SEEDS = tuple(range(10))`, `sweep_episodes = 30` (in Parts 3 and 4b), and Q-learning settings `alpha = 0.5`, `alpha_half_life = 50.0`, `epsilon = 0.2`, scored by `score_policy` (endless shop from `start_stock = 5`).

**Part 3 — Baseline shop (K = 0, 10 seeds):**
- **Value iteration:** 1 run, score 8,460.2 tenge, regret 0.0, 0 env steps, 25,476 backups, 0.03 s/run.
- **Order-up-to sweep:** 10 runs, score mean 8,460.2 (sd 0.0, min 8,460.2, max 8,460.2), regret mean 0.0, 33,000 env steps, 0 backups, 0.65 s/run (picked level 4 on all 10 seeds).
- **Q-learning:** 10 runs, score mean 8,421.0 (sd 41.5, min 8,341.5, max 8,460.2), regret mean 39.2, 100,000 env steps, 100,000 backups, 4.12 s/run.

**Part 4a & 4b — Choice of fee K = 100 (10 seeds):**
In Part 4a, the regret of the best order-up-to rule (level 4) grew with `K`: 0.0 at K = 0, 54.3 at K = 50, 352.1 at K = 100, 983.3 at K = 200, 1,896.2 at K = 300, and 2,864.5 at K = 400. I chose **K = 100 tenge** (half the 200-tenge unit profit margin) because it is the first fee where the structural loss of order-up-to becomes clearly visible and economically meaningful (352.1 tenge, whereas K = 50 loses only 54.3 tenge), while keeping the shop's overall return strongly positive. At K = 100:
- **Value iteration:** 1 run, score 7,123.3 tenge, regret 0.0, 0 env steps, 25,146 backups, 0.02 s/run (`order up to 5 when stock <= 2`).
- **Order-up-to sweep:** 10 runs, score mean 6,771.2 (sd 0.0, min 6,771.2, max 6,771.2), regret mean 352.1, 33,000 env steps, 0 backups, 0.64 s/run (picked level 4 on all 10 seeds).
- **Q-learning:** 10 runs, score mean 7,041.5 (sd 86.7, min 6,827.3, max 7,123.3), regret mean 81.8, 100,000 env steps, 100,000 backups, 4.13 s/run.

**Part 4c — Matched day budgets at K = 100 (10 seeds):**
- **1,000 days:** Q-learning regret mean 844.1 (sd 339.8, max 1,330.3) vs. sweep (2 episodes, 2,200 days used) mean 370.9 (max 540.3).
- **3,000 days:** Q-learning mean 330.4 (sd 286.2, max 905.5) vs. sweep (2 episodes, 2,200 days used) mean 370.9 (max 540.3).
- **10,000 days:** Q-learning mean 136.0 (sd 152.5, max 490.8) vs. sweep (9 episodes, 9,900 days used) mean 370.9 (max 540.3).
- **30,000 days:** Q-learning mean 81.1 (sd 64.5, max 233.2) vs. sweep (27 episodes, 29,700 days used) mean 352.1 (max 352.1).
- **100,000 days:** Q-learning mean 81.8 (sd 86.7, max 296.0) vs. sweep (90 episodes, 99,000 days used) mean 352.1 (max 352.1).

**Why regret and shared seeds:** Regret (`optimum - score`) measures the exact tenge lost relative to the best possible policy on a consistent scale starting at 0, whereas raw scores can become negative at high fees (making percentage comparisons meaningless). Using the same 10 seeds across stochastic routes controls for random demand streams, ensuring differences come from the algorithms rather than luckier demand draws.

## 4. The choice, and what would reverse it

**Recommendation:** For a shop manager who **does not know the demand distribution** (cannot build `P` and `R`), faces a **fixed delivery fee (K = 100)**, and has **access to a simulator or at least 10,000 days of interaction** (where one simulated day is cheap), I recommend **Q-learning**.

- **Why it wins:** At K = 100 and 10,000 days, Q-learning beats the order-up-to sweep on both average regret (136.0 vs. 370.9 tenge, saving 234.9 tenge) and worst-case regret across 10 seeds (490.8 vs. 540.3 tenge). At 30,000–100,000 days, Q-learning cuts mean regret to 81.1–81.8 tenge (max 233.2–296.0), beating the sweep's structural floor of 352.1 tenge by roughly 270 tenge at a compute cost of only ~4.1 seconds.

**What would reverse this recommendation:**
- **If the manager knows (or can reliably estimate) the demand distribution `P` and costs `R`:** Switch immediately to **value iteration**. It achieves 0.0 regret in 0.02–0.03 seconds with 0 environment days, strictly dominating both Q-learning and the sweep.
- **If there is no fixed delivery fee (K = 0) and the model is unknown:** Switch to **order-up-to sweep**. It achieves 0.0 regret (sd 0.0) in 0.65 s with 33,000 days, beating Q-learning's 39.2 mean regret (sd 41.5) in 4.12 s with 100,000 days.
- **If each day is a real calendar day and the budget is tight (under ~3,000–10,000 days):** Even at K = 100, **Q-learning is too risky** at 1,000 days (mean regret 844.1, max 1,330.3) and still has a worse worst-case outcome at 3,000 days (max 905.5 vs. sweep's 540.3). In a real shop where 10,000 days is over 27 years, a manager should not run raw tabular Q-learning live; they should either estimate the demand distribution from a few weeks of sales and run value iteration, or use a structured heuristic like the sweep (or a 2D `(s, S)` sweep).

## 5. What this comparison cannot settle

Several limits prevent this experiment from establishing a universal ranking:

- **Small sample of seeds (10 seeds):** At K = 100 and 3,000 days, Q-learning's mean regret (330.4) is lower than the sweep's (370.9) by only 40.5 tenge, which is far smaller than Q-learning's standard deviation across seeds (286.2 tenge). Similarly, the difference between Q-learning at 30,000 days (81.1, sd 64.5) and 100,000 days (81.8, sd 86.7) is pure seed noise, not a real degradation.
- **Single shop geometry and fixed hyperparameters:** All runs tested one 11-state shop (`capacity = 10`, `mean_demand = 2.48`) and one untuned Q-learning configuration (`alpha = 0.5`, `alpha_half_life = 50.0`, `epsilon = 0.2`, no epsilon decay). Decaying `epsilon` over time or tuning `alpha_half_life` could significantly reduce Q-learning's 81.8-tenge residual regret at 100,000 days.
- **Unfairly restricted baseline at K > 0:** The sweep only searched 1D order-up-to policies. A 2D `(s, S)` sweep would include the true optimum at K = 100 and might outperform tabular Q-learning at intermediate budgets.

To make the conclusion more reliable, I would run at least 50 seeds to tighten confidence intervals around the 3,000–10,000 day crossover, test decaying-epsilon Q-learning, and compare against a 2D `(s, S)` sweep and a model-based baseline that estimates `demand_probs` from observed days and runs value iteration. Accordingly, my Section 4 recommendation applies specifically to the tested tabular Q-learning setup versus the 1D order-up-to sweep on this 11-state shop, and should be treated as tentative near the 3,000-day boundary.

## 6. AI-use declaration

I used Gemini as an AI assistant during this assignment. Specifically, I used it to:
- Clarify the lab requirements, commit order (`DECOMPOSITION.md` first), and the structure of `DECOMPOSITION.md` and `JUSTIFICATION.md`.
- Draft and verify the Python implementations of `bellman_backup`, `epsilon_greedy`, and `q_update` in Part 2 of the notebook.
- Help organize and articulate the analysis of my empirical results from Parts 3, 4a, 4b, and 4c into clear English prose.

All code was executed directly in my Google Colab notebook, all self-checks (`check_bellman_backup` and `check_q_learning`) were verified by running the notebook cells, and every numerical result quoted in `JUSTIFICATION.md` was taken directly from my own notebook output and `results.json`.
