"""
L3 diagnostic experiments addressing Major 2 (L3 failure analysis) and Minor 6 (planning sweep ablation).

Measures:
  1. Tuple coverage: fraction of (s, x_int, a_exec) visited vs 64*8*8 = 4096
  2. Intention diversity: entropy of degraded controller's x_int across visited states
  3. Planning error: max Bellman residual after planning sweeps
  4. Planning sweep ablation: eval performance vs num_sweeps in {1, 3, 10}
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")
import numpy as np
from scipy import stats

from causal_gym.core import Task
from causal_rl.algo.ctf_do.ucbvi import UCBVI
from indus_scm import ActionDiscretiser, IBDiscretiser, IndustrialBenchmarkPCH

BINS_PER_DIM = 2
EPISODES = 800
HORIZON = 30
EVAL_EPISODES = 120
DELTA = 0.1
EPSILON = 0.05
SEEDS = [42, 123, 456]
NOISE_STD = 0.0  # representative noise level

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

disc = IBDiscretiser(bins_per_dim=BINS_PER_DIM)
act = ActionDiscretiser(coarse=True)  # 8 actions
TOTAL_TUPLES = disc.n_states * act.n_actions * act.n_actions  # 64*8*8 = 4096


def stuck_max(obs, setpoint=None):
    return np.array([1.0, 1.0, 1.0], dtype=np.float32)


def make_env(learning_regime, noise_std):
    return IndustrialBenchmarkPCH(
        task=Task(learning_regime=learning_regime),
        actuator_noise_std=noise_std,
        reward_scale=500.0,
        policy=stuck_max,
    )


def compute_entropy(counts):
    """Entropy of a categorical distribution from counts, in bits."""
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def run_diagnostics(seed, num_sweeps=3):
    """Train UCB-VI and collect diagnostic metrics."""
    env = make_env("ctf_do", NOISE_STD)
    agent = UCBVI(
        num_states=disc.n_states,
        n_actions=act.n_actions,
        horizon=HORIZON,
        delta=DELTA,
        epsilon=EPSILON,
        seed=seed,
    )

    # Track diagnostics
    visited_tuples = set()          # (s, x_int, a_exec)
    x_int_counts = np.zeros(act.n_actions, dtype=np.int64)   # intention distribution
    state_visits = np.zeros(disc.n_states, dtype=np.int64)
    max_bellman_residuals = []      # per-episode planning error
    returns = []

    for ep in range(EPISODES):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_return = 0.0

        # Record planning error: max Bellman residual = ||Q_new - Q_old||_inf
        Q_before = agent.Q.copy()
        agent.plan(num_sweeps=num_sweeps)
        bellman_res = float(np.max(np.abs(agent.Q - Q_before)))
        max_bellman_residuals.append(bellman_res)

        for _ in range(HORIZON):
            chosen = {}

            def policy(o, intuition):
                x_idx = act.to_idx(intuition)
                a_idx = agent.act(s, x_idx)
                chosen["x_idx"] = x_idx
                chosen["a_idx"] = a_idx
                return act(a_idx)

            obs_next, r, term, trunc, info = env.ctf_do(policy)
            s_next = disc(obs_next)
            x_idx = chosen["x_idx"]
            intended = act(chosen["a_idx"])
            exec_idx = act.to_idx(info.get("executed_action", intended))

            # Track tuple coverage
            visited_tuples.add((s, x_idx, exec_idx))
            x_int_counts[x_idx] += 1
            state_visits[s] += 1

            agent.update(s, x_idx, exec_idx, r, s_next)
            ep_return += r
            s = s_next
            if term or trunc:
                break
        returns.append(ep_return)

    env.close()

    # Compute metrics
    tuple_coverage = len(visited_tuples) / TOTAL_TUPLES
    intention_entropy = compute_entropy(x_int_counts)

    # Measure x_int-state correlation: for each state, what's the dominant x_int?
    # Actually, the degraded controller's action is constant [1,1,1], so x_int
    # should be the same index every time.
    unique_x_int = len(set(t[1] for t in visited_tuples))

    # Eval
    eval_returns = evaluate_l3(agent, seed + 10000)

    return {
        "seed": seed,
        "num_sweeps": num_sweeps,
        "tuple_coverage_pct": round(tuple_coverage * 100, 2),
        "unique_tuples_visited": len(visited_tuples),
        "total_possible_tuples": TOTAL_TUPLES,
        "intention_entropy_bits": round(intention_entropy, 4),
        "max_possible_entropy": round(np.log2(act.n_actions), 4),
        "unique_x_int_values": unique_x_int,
        "x_int_distribution": x_int_counts.tolist(),
        "num_states_visited": int(np.sum(state_visits > 0)),
        "mean_bellman_residual_first10": round(float(np.mean(max_bellman_residuals[:10])), 6),
        "mean_bellman_residual_last10": round(float(np.mean(max_bellman_residuals[-10:])), 6),
        "train_return_final100": round(float(np.mean(returns[-100:])), 4),
        "eval_mean": round(float(np.mean(eval_returns)), 4),
        "eval_std": round(float(np.std(eval_returns)), 4),
    }


def evaluate_l3(agent, eval_seed):
    env = make_env("ctf_do", NOISE_STD)
    returns = []
    for ep in range(EVAL_EPISODES):
        obs, _ = env.reset(seed=eval_seed + ep)
        s = disc(obs)
        ep_return = 0.0
        for _ in range(HORIZON):
            chosen = {}

            def policy(o, intuition):
                x_idx = act.to_idx(intuition)
                a_idx = int(np.argmax(agent.Q[s, x_idx]))
                chosen["a_idx"] = a_idx
                return act(a_idx)

            obs, r, term, trunc, _ = env.ctf_do(policy)
            ep_return += r
            s = disc(obs)
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return np.asarray(returns)


def run_planning_ablation():
    """Run UCB-VI with num_sweeps in {1, 3, 10}, 3 seeds each."""
    results = []
    for num_sweeps in [1, 3, 10]:
        for seed in SEEDS:
            print(f"  sweep={num_sweeps}, seed={seed} ...", flush=True)
            diag = run_diagnostics(seed, num_sweeps=num_sweeps)
            diag["experiment"] = "planning_ablation"
            results.append(diag)
    return results


def main():
    t0 = time.time()
    print("=== L3 Diagnostic Experiments ===")
    print(f"States={disc.n_states}, Actions={act.n_actions}, "
          f"Total tuples={TOTAL_TUPLES}, Noise={NOISE_STD}")
    print(f"Seeds={SEEDS}, Episodes={EPISODES}, Horizon={HORIZON}")

    # --- Part 1: Diagnostics with default 3 sweeps, stuck_max ---
    print("\n--- Part 1: Tuple coverage and intention diversity (3 sweeps) ---")
    diag_results = []
    for seed in SEEDS:
        print(f"  seed={seed} ...", flush=True)
        d = run_diagnostics(seed, num_sweeps=3)
        d["experiment"] = "l3_diagnostics"
        diag_results.append(d)

    # --- Part 2: Planning sweep ablation ---
    print("\n--- Part 2: Planning sweep ablation (1, 3, 10 sweeps) ---")
    ablation_results = run_planning_ablation()

    # Aggregate
    all_results = diag_results + ablation_results

    # Summary
    print("\n=== Diagnostic Summary (3 sweeps, across seeds) ===")
    coverages = [d["tuple_coverage_pct"] for d in diag_results]
    entropies = [d["intention_entropy_bits"] for d in diag_results]
    uniq_x = [d["unique_x_int_values"] for d in diag_results]
    print(f"  Tuple coverage: {np.mean(coverages):.1f}% (range {min(coverages):.1f}-{max(coverages):.1f})")
    print(f"  Intention entropy: {np.mean(entropies):.3f} bits (max possible: {diag_results[0]['max_possible_entropy']})")
    print(f"  Unique x_int values: {uniq_x}")
    print(f"  States visited: {diag_results[0]['num_states_visited']}")
    for d in diag_results:
        print(f"  seed={d['seed']}: coverage={d['tuple_coverage_pct']}%, "
              f"entropy={d['intention_entropy_bits']} bits, "
              f"eval_mean={d['eval_mean']:.2f}")

    print("\n=== Planning Ablation Summary ===")
    for sw in [1, 3, 10]:
        group = [d for d in ablation_results if d["num_sweeps"] == sw]
        evals = [d["eval_mean"] for d in group]
        print(f"  sweeps={sw}: eval_mean={np.mean(evals):.2f} (seeds: {evals})")

    payload = {
        "config": {
            "bins_per_dim": BINS_PER_DIM,
            "states": disc.n_states,
            "actions": act.n_actions,
            "total_tuples": TOTAL_TUPLES,
            "episodes": EPISODES,
            "horizon": HORIZON,
            "noise_std": NOISE_STD,
            "seeds": SEEDS,
            "degradation": "stuck_max",
        },
        "diagnostics": diag_results,
        "planning_ablation": ablation_results,
    }
    out_path = OUTPUT_DIR / "l3_diagnostics.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out_path}")
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
