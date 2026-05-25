"""
L3-lite experiment (Major 2): UCB-Q with state augmentation by x_int.

This isolates the effect of adding intention information from the effect of
model-based planning and 3D table structure.

L3-lite: state space = 64 * 8 = 512 (s combined with x_int as state index)
         Q-table = 512 * 8 = 4096 entries
         Same total parameters as L3's 64*8*8=4096, but as a flat 2D table.

Compare:
  L2:      UCB-Q, 64*8 = 512 Q-table, no x_int info
  L3-lite: UCB-Q, 512*8 = 4096 Q-table, x_int as state augmentation
  L3:      UCB-VI, 64*8*8 = 4096 Q-table + planning, x_int info
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from causal_gym.core import Task
from causal_rl.algo.ctf_do.ucbq import UCBQ
from indus_scm import ActionDiscretiser, IBDiscretiser, IndustrialBenchmarkPCH

BINS_PER_DIM = 2
EPISODES = 800
HORIZON = 30
EVAL_EPISODES = 120
DELTA = 0.1
SEEDS = [42, 123, 456, 789, 2024]
NOISE_LEVELS = [0.0, 0.15]

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

disc = IBDiscretiser(bins_per_dim=BINS_PER_DIM)
act8 = ActionDiscretiser(coarse=True)


def stuck_max(obs, setpoint=None):
    return np.array([1.0, 1.0, 1.0], dtype=np.float32)


def partial_saturation(obs, setpoint=None):
    return np.array([1.0, -1.0, 1.0], dtype=np.float32)


def state_dependent_bias(obs, setpoint=None):
    obs = np.asarray(obs, dtype=np.float32)
    if obs[1] < 50.0 or obs[3] < 50.0:
        return np.array([1.0, 1.0, -1.0], dtype=np.float32)
    return np.array([1.0, -1.0, 1.0], dtype=np.float32)


DEGRADATIONS = [
    ("stuck_max", "Stuck max [1,1,1]", stuck_max),
    ("partial_sat", "Partial sat. [1,-1,1]", partial_saturation),
    ("state_bias", "State-dependent bias", state_dependent_bias),
]


def train_l3_lite(degradation, noise_std, seed):
    """UCB-Q with augmented state (s, x_int) — through ctf_do interface."""
    env = IndustrialBenchmarkPCH(
        task=Task("ctf_do"),
        actuator_noise_std=noise_std,
        reward_scale=500.0,
        policy=degradation,
    )
    n_states_aug = disc.n_states * act8.n_actions  # 64 * 8 = 512
    agent = UCBQ(n_states=n_states_aug, n_actions=act8.n_actions, delta=DELTA)
    returns = []

    for ep in range(EPISODES):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_return = 0.0
        for _ in range(HORIZON):
            chosen = {}

            def policy(o, intuition):
                x_idx = act8.to_idx(intuition)
                s_aug = s * act8.n_actions + x_idx  # augmented state
                a_idx = agent.act(s_aug)
                chosen["x_idx"] = x_idx
                chosen["s_aug"] = s_aug
                chosen["a_idx"] = a_idx
                return act8(a_idx)

            obs_next, r, term, trunc, info = env.ctf_do(policy)
            s_next = disc(obs_next)
            intended = act8(chosen["a_idx"])
            exec_idx = act8.to_idx(info.get("executed_action", intended))
            agent.update(chosen["s_aug"], exec_idx, r,
                        s_next * act8.n_actions + chosen["x_idx"])
            ep_return += r
            s = s_next
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return agent, returns


def evaluate_l3_lite(agent, degradation, noise_std, eval_seed):
    """Evaluate L3-lite agent."""
    env = IndustrialBenchmarkPCH(
        task=Task("ctf_do"),
        actuator_noise_std=noise_std,
        reward_scale=500.0,
        policy=degradation,
    )
    returns = []
    for ep in range(EVAL_EPISODES):
        obs, _ = env.reset(seed=eval_seed + ep)
        s = disc(obs)
        ep_return = 0.0
        for _ in range(HORIZON):
            def policy(o, intuition):
                x_idx = act8.to_idx(intuition)
                s_aug = s * act8.n_actions + x_idx
                a_idx = int(np.argmax(agent.Q[s_aug]))
                return act8(a_idx)

            obs, r, term, trunc, _ = env.ctf_do(policy)
            ep_return += r
            s = disc(obs)
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return np.asarray(returns)


def main():
    t0 = time.time()
    print("=== L3-lite Experiment ===")
    print(f"States: {disc.n_states} base, {disc.n_states * act8.n_actions} augmented")
    print(f"Q-table: {disc.n_states * act8.n_actions} * {act8.n_actions} = "
          f"{disc.n_states * act8.n_actions * act8.n_actions}")
    print(f"Seeds: {SEEDS}, Episodes: {EPISODES}")

    results = []
    for deg_name, deg_label, deg_fn in DEGRADATIONS:
        for noise in NOISE_LEVELS:
            print(f"\n--- {deg_name}, noise={noise} ---", flush=True)
            for seed in SEEDS:
                t_seed = time.time()
                agent, returns = train_l3_lite(deg_fn, noise, seed)
                eval_returns = evaluate_l3_lite(agent, deg_fn, noise, 10000 + seed)
                results.append({
                    "degradation": deg_name,
                    "degradation_label": deg_label,
                    "noise": noise,
                    "seed": seed,
                    "method": "UCB-Q L3-lite",
                    "eval_mean": float(np.mean(eval_returns)),
                    "eval_std": float(np.std(eval_returns)),
                    "train_last100": float(np.mean(returns[-100:])),
                })
                print(f"  seed={seed}: eval={np.mean(eval_returns):.2f} "
                      f"({time.time() - t_seed:.1f}s)", flush=True)

    # Compute summary stats
    from scipy import stats as sp_stats
    summary = []
    keys = sorted({(r["degradation"], r["noise"]) for r in results})
    for deg, noise in keys:
        group = [r for r in results if r["degradation"] == deg and r["noise"] == noise]
        means = np.array([r["eval_mean"] for r in group])
        m, ci = float(np.mean(means)), float(sp_stats.sem(means) * sp_stats.t.ppf(0.975, len(means) - 1))
        summary.append({
            "degradation": deg,
            "noise": noise,
            "method": "UCB-Q L3-lite",
            "mean": m,
            "ci95": ci,
            "seeds": [r["eval_mean"] for r in group],
        })
        print(f"\n{deg:15s} noise={noise}: {m:.2f} +/- {ci:.2f}")
        print(f"  Per-seed: {[f'{x:.2f}' for x in means]}")

    payload = {"config": {"bins_per_dim": BINS_PER_DIM, "augmented_states": disc.n_states * act8.n_actions,
                          "q_table_size": disc.n_states * act8.n_actions * act8.n_actions,
                          "episodes": EPISODES, "horizon": HORIZON, "seeds": SEEDS},
               "results": results, "summary": summary}
    out_path = OUTPUT_DIR / "l3_lite_results.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out_path}")
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
