"""
Reviewer-driven supplementary experiments for the industrial controller paper.

This script addresses the main review risks:
  - fair L2/L3 comparison under the same 8-action space;
  - non-causal baselines (random intervention and epsilon-greedy Q-learning);
  - multiple degraded-controller policies rather than only a constant worst action;
  - seed-level statistics rather than pooled rollout pseudo-replication;
  - a small capacity check comparing UCB-Q with 8 versus 27 actions.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from causal_gym.core import Task
from causal_rl.algo.ctf_do.ucbq import UCBQ
from causal_rl.algo.ctf_do.ucbvi import UCBVI
from indus_scm import ActionDiscretiser, IBDiscretiser, IndustrialBenchmarkPCH


BINS_PER_DIM = int(os.environ.get("REV_BINS_PER_DIM", "2"))
EPISODES = int(os.environ.get("REV_EPISODES", "800"))
HORIZON = int(os.environ.get("REV_HORIZON", "30"))
EVAL_EPISODES = int(os.environ.get("REV_EVAL_EPISODES", "120"))
DELTA = float(os.environ.get("REV_DELTA", "0.1"))
EPSILON = float(os.environ.get("REV_EPSILON", "0.05"))
Q_EPSILON = float(os.environ.get("REV_Q_EPSILON", "0.1"))
PLAN_SWEEPS = int(os.environ.get("REV_PLAN_SWEEPS", "3"))
NOISE_LEVELS = [float(x) for x in os.environ.get("REV_NOISE_LEVELS", "0.0,0.15").split(",")]
SEEDS = [int(x) for x in os.environ.get("REV_SEEDS", "42,123,456,789,2024").split(",")]

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
PAPER_FIG_DIR = Path(__file__).resolve().parents[2] / "paper" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

disc = IBDiscretiser(bins_per_dim=BINS_PER_DIM)
act8 = ActionDiscretiser(coarse=True)
act27 = ActionDiscretiser(coarse=False)


@dataclass(frozen=True)
class Degradation:
    name: str
    label: str
    policy: object


def stuck_max(obs, setpoint=None):
    return np.array([1.0, 1.0, 1.0], dtype=np.float32)


def partial_saturation(obs, setpoint=None):
    return np.array([1.0, -1.0, 1.0], dtype=np.float32)


def state_dependent_bias(obs, setpoint=None):
    # A simple drifting-controller proxy: the first actuator is saturated high,
    # while the remaining channels switch with the visible operating region.
    obs = np.asarray(obs, dtype=np.float32)
    if obs[1] < 50.0 or obs[3] < 50.0:
        return np.array([1.0, 1.0, -1.0], dtype=np.float32)
    return np.array([1.0, -1.0, 1.0], dtype=np.float32)


DEGRADATIONS = [
    Degradation("stuck_max", "Stuck max [1,1,1]", stuck_max),
    Degradation("partial_sat", "Partial saturation [1,-1,1]", partial_saturation),
    Degradation("state_bias", "State-dependent bias", state_dependent_bias),
]


class EpsilonQLearning:
    def __init__(self, n_states, n_actions, epsilon=0.1, seed=0):
        self.S = n_states
        self.A = n_actions
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)
        self.N = np.ones((n_states, n_actions), dtype=np.float64)

    def act(self, s):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.A))
        return int(np.argmax(self.Q[s]))

    def update(self, s, a, r, s_next):
        self.N[s, a] += 1.0
        alpha = 1.0 / self.N[s, a]
        target = r + np.max(self.Q[s_next])
        self.Q[s, a] = (1.0 - alpha) * self.Q[s, a] + alpha * target


def make_env(learning_regime, noise_std, degradation):
    return IndustrialBenchmarkPCH(
        task=Task(learning_regime=learning_regime),
        actuator_noise_std=noise_std,
        reward_scale=500.0,
        policy=degradation.policy,
    )


def train_l2_ucbq(action_disc, degradation, noise_std, seed):
    env = make_env("do", noise_std, degradation)
    agent = UCBQ(n_states=disc.n_states, n_actions=action_disc.n_actions, delta=DELTA)
    returns = []
    for ep in range(EPISODES):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_return = 0.0
        for _ in range(HORIZON):
            a_idx = agent.act(s)
            intended = action_disc(a_idx)
            obs_next, r, term, trunc, info = env.do(lambda o, a=intended: a)
            s_next = disc(obs_next)
            exec_idx = action_disc.to_idx(info.get("executed_action", intended))
            agent.update(s, exec_idx, r, s_next)
            ep_return += r
            s = s_next
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return agent, returns


def train_l2_qlearning(action_disc, degradation, noise_std, seed):
    env = make_env("do", noise_std, degradation)
    agent = EpsilonQLearning(disc.n_states, action_disc.n_actions, epsilon=Q_EPSILON, seed=seed)
    returns = []
    for ep in range(EPISODES):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_return = 0.0
        for _ in range(HORIZON):
            a_idx = agent.act(s)
            intended = action_disc(a_idx)
            obs_next, r, term, trunc, info = env.do(lambda o, a=intended: a)
            s_next = disc(obs_next)
            exec_idx = action_disc.to_idx(info.get("executed_action", intended))
            agent.update(s, exec_idx, r, s_next)
            ep_return += r
            s = s_next
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return agent, returns


def train_l3_ucbvi(action_disc, degradation, noise_std, seed):
    env = make_env("ctf_do", noise_std, degradation)
    agent = UCBVI(
        num_states=disc.n_states,
        n_actions=action_disc.n_actions,
        horizon=HORIZON,
        delta=DELTA,
        epsilon=EPSILON,
        seed=seed,
    )
    returns = []
    for ep in range(EPISODES):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_return = 0.0
        agent.plan(num_sweeps=PLAN_SWEEPS)
        for _ in range(HORIZON):
            chosen = {}

            def policy(o, intuition):
                x_idx = action_disc.to_idx(intuition)
                a_idx = agent.act(s, x_idx)
                chosen["x_idx"] = x_idx
                chosen["a_idx"] = a_idx
                return action_disc(a_idx)

            obs_next, r, term, trunc, info = env.ctf_do(policy)
            s_next = disc(obs_next)
            intended = action_disc(chosen["a_idx"])
            exec_idx = action_disc.to_idx(info.get("executed_action", intended))
            agent.update(s, chosen["x_idx"], exec_idx, r, s_next)
            ep_return += r
            s = s_next
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return agent, returns


def evaluate_l1(degradation, noise_std, seed):
    env = make_env("see", noise_std, degradation)
    returns = []
    for ep in range(EVAL_EPISODES):
        env.reset(seed=seed + ep)
        ep_return = 0.0
        for _ in range(HORIZON):
            _, r, term, trunc, _ = env.see()
            ep_return += r
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return np.asarray(returns)


def evaluate_random(action_disc, degradation, noise_std, seed):
    env = make_env("do", noise_std, degradation)
    rng = np.random.default_rng(seed)
    returns = []
    for ep in range(EVAL_EPISODES):
        env.reset(seed=seed + ep)
        ep_return = 0.0
        for _ in range(HORIZON):
            a_idx = int(rng.integers(action_disc.n_actions))
            _, r, term, trunc, _ = env.do(lambda o, a=action_disc(a_idx): a)
            ep_return += r
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return np.asarray(returns)


def evaluate_agent(agent, action_disc, degradation, noise_std, seed, mode):
    env = make_env("ctf_do" if mode == "l3" else "do", noise_std, degradation)
    returns = []
    for ep in range(EVAL_EPISODES):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_return = 0.0
        for _ in range(HORIZON):
            if mode == "l3":
                chosen = {}

                def policy(o, intuition):
                    x_idx = action_disc.to_idx(intuition)
                    a_idx = int(np.argmax(agent.Q[s, x_idx]))
                    chosen["a_idx"] = a_idx
                    return action_disc(a_idx)

                obs, r, term, trunc, _ = env.ctf_do(policy)
            else:
                a_idx = int(np.argmax(agent.Q[s]))
                obs, r, term, trunc, _ = env.do(lambda o, a=action_disc(a_idx): a)
            ep_return += r
            s = disc(obs)
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return np.asarray(returns)


def mean_ci(values):
    values = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, 0.0
    sem = stats.sem(values)
    ci = float(sem * stats.t.ppf(0.975, len(values) - 1))
    return mean, ci


def run():
    raw = []
    t_all = time.time()
    for degradation in DEGRADATIONS:
        for noise_std in NOISE_LEVELS:
            print(f"\n=== {degradation.name} | noise={noise_std} ===", flush=True)
            for seed in SEEDS:
                t0 = time.time()
                eval_seed = 10000 + seed

                l1 = evaluate_l1(degradation, noise_std, eval_seed)
                rnd = evaluate_random(act8, degradation, noise_std, eval_seed)

                q_agent, q_train = train_l2_qlearning(act8, degradation, noise_std, seed)
                q_eval = evaluate_agent(q_agent, act8, degradation, noise_std, eval_seed, mode="l2")

                ucbq8_agent, ucbq8_train = train_l2_ucbq(act8, degradation, noise_std, seed)
                ucbq8_eval = evaluate_agent(ucbq8_agent, act8, degradation, noise_std, eval_seed, mode="l2")

                ucbvi8_agent, ucbvi8_train = train_l3_ucbvi(act8, degradation, noise_std, seed)
                ucbvi8_eval = evaluate_agent(ucbvi8_agent, act8, degradation, noise_std, eval_seed, mode="l3")

                ucbq27_agent, _ = train_l2_ucbq(act27, degradation, noise_std, seed)
                ucbq27_eval = evaluate_agent(ucbq27_agent, act27, degradation, noise_std, eval_seed, mode="l2")

                methods = {
                    "L1 degraded": l1,
                    "Random do": rnd,
                    "Q-learning L2-8": q_eval,
                    "UCB-Q L2-8": ucbq8_eval,
                    "UCB-VI L3-8": ucbvi8_eval,
                    "UCB-Q L2-27": ucbq27_eval,
                }
                for method, returns in methods.items():
                    raw.append(
                        {
                            "degradation": degradation.name,
                            "degradation_label": degradation.label,
                            "noise": noise_std,
                            "seed": seed,
                            "method": method,
                            "eval_mean": float(np.mean(returns)),
                            "eval_std": float(np.std(returns)),
                            "train_last100": float(np.mean(ucbq8_train[-100:]))
                            if method == "UCB-Q L2-8"
                            else float(np.mean(ucbvi8_train[-100:]))
                            if method == "UCB-VI L3-8"
                            else float(np.mean(q_train[-100:]))
                            if method == "Q-learning L2-8"
                            else None,
                        }
                    )
                print(
                    f"seed={seed}: L1={np.mean(l1):.2f}, Rand={np.mean(rnd):.2f}, "
                    f"Q={np.mean(q_eval):.2f}, L2-8={np.mean(ucbq8_eval):.2f}, "
                    f"L3-8={np.mean(ucbvi8_eval):.2f}, L2-27={np.mean(ucbq27_eval):.2f} "
                    f"({time.time() - t0:.1f}s)",
                    flush=True,
                )

    summary = summarize(raw)
    payload = {
        "config": {
            "bins_per_dim": BINS_PER_DIM,
            "states": disc.n_states,
            "episodes": EPISODES,
            "horizon": HORIZON,
            "eval_episodes": EVAL_EPISODES,
            "seeds": SEEDS,
            "noise_levels": NOISE_LEVELS,
            "delta": DELTA,
            "epsilon": EPSILON,
            "q_epsilon": Q_EPSILON,
            "plan_sweeps": PLAN_SWEEPS,
            "elapsed_sec": time.time() - t_all,
        },
        "raw": raw,
        "summary": summary,
    }
    out_json = OUTPUT_DIR / "revision_results.json"
    out_json.write_text(json.dumps(payload, indent=2))
    write_csv(summary)
    make_figure(summary, raw)
    print(f"\nWrote {out_json}")
    print(f"Elapsed: {time.time() - t_all:.1f}s")


def summarize(raw):
    rows = []
    key_fields = ["degradation", "degradation_label", "noise", "method"]
    keys = sorted({tuple(item[k] for k in key_fields) for item in raw})
    for key in keys:
        group = [item for item in raw if tuple(item[k] for k in key_fields) == key]
        seed_means = np.array([item["eval_mean"] for item in group], dtype=np.float64)
        mean, ci = mean_ci(seed_means)
        row = dict(zip(key_fields, key))
        row.update(
            {
                "mean": mean,
                "ci95": ci,
                "seed_std": float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0,
                "n_seeds": len(seed_means),
            }
        )
        rows.append(row)

    for row in rows:
        base = next(
            r
            for r in rows
            if r["degradation"] == row["degradation"]
            and r["noise"] == row["noise"]
            and r["method"] == "L1 degraded"
        )
        row["improvement_pct"] = (row["mean"] - base["mean"]) / abs(base["mean"]) * 100.0

        if row["method"] != "L1 degraded":
            paired = []
            base_vals = []
            for item in raw:
                if (
                    item["degradation"] == row["degradation"]
                    and item["noise"] == row["noise"]
                    and item["method"] == row["method"]
                ):
                    b = next(
                        x
                        for x in raw
                        if x["degradation"] == item["degradation"]
                        and x["noise"] == item["noise"]
                        and x["seed"] == item["seed"]
                        and x["method"] == "L1 degraded"
                    )
                    paired.append(item["eval_mean"])
                    base_vals.append(b["eval_mean"])
            if len(paired) > 1:
                row["p_vs_l1_seed_level"] = float(stats.ttest_rel(paired, base_vals).pvalue)
            else:
                row["p_vs_l1_seed_level"] = None

    return rows


def write_csv(summary):
    fields = [
        "degradation",
        "degradation_label",
        "noise",
        "method",
        "mean",
        "ci95",
        "seed_std",
        "n_seeds",
        "improvement_pct",
        "p_vs_l1_seed_level",
    ]
    path = OUTPUT_DIR / "revision_summary.csv"
    lines = [",".join(fields)]
    for row in summary:
        vals = []
        for f in fields:
            v = row.get(f)
            if isinstance(v, float):
                vals.append(f"{v:.6g}")
            else:
                vals.append("" if v is None else str(v))
        lines.append(",".join(vals))
    path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {path}")


def make_figure(summary, raw):
    methods_main = ["L1 degraded", "Random do", "Q-learning L2-8", "UCB-Q L2-8", "UCB-VI L3-8"]
    colors = {
        "L1 degraded": "crimson",
        "Random do": "gray",
        "Q-learning L2-8": "#7a9cc6",
        "UCB-Q L2-8": "steelblue",
        "UCB-VI L3-8": "darkorange",
        "UCB-Q L2-27": "seagreen",
    }
    fig, axes = plt.subplots(len(DEGRADATIONS), len(NOISE_LEVELS), figsize=(14, 12), sharey=True)
    if len(DEGRADATIONS) == 1:
        axes = np.expand_dims(axes, axis=0)
    if len(NOISE_LEVELS) == 1:
        axes = np.expand_dims(axes, axis=1)

    for i, degradation in enumerate(DEGRADATIONS):
        for j, noise_std in enumerate(NOISE_LEVELS):
            ax = axes[i, j]
            rows = [
                r
                for r in summary
                if r["degradation"] == degradation.name
                and r["noise"] == noise_std
                and r["method"] in methods_main
            ]
            rows = sorted(rows, key=lambda r: methods_main.index(r["method"]))
            x = np.arange(len(rows))
            ax.bar(
                x,
                [r["mean"] for r in rows],
                yerr=[r["ci95"] for r in rows],
                color=[colors[r["method"]] for r in rows],
                alpha=0.82,
                capsize=4,
            )
            for k, r in enumerate(rows):
                vals = [
                    item["eval_mean"]
                    for item in raw
                    if item["degradation"] == degradation.name
                    and item["noise"] == noise_std
                    and item["method"] == r["method"]
                ]
                ax.scatter(np.full(len(vals), k), vals, s=18, color="black", alpha=0.55, zorder=3)
            ax.set_title(f"{degradation.label}, noise={noise_std}")
            ax.set_xticks(x)
            ax.set_xticklabels([r["method"].replace(" ", "\n") for r in rows], fontsize=8)
            ax.grid(axis="y", alpha=0.25)
            if j == 0:
                ax.set_ylabel("Mean return across seeds")

    fig.suptitle("Reviewer-driven validation: matched 8-action comparison across degraded controllers", y=0.995)
    fig.tight_layout()
    for out_dir in [OUTPUT_DIR, PAPER_FIG_DIR]:
        for ext in ["pdf", "png"]:
            path = out_dir / f"fig5_revision_validation.{ext}"
            fig.savefig(path, bbox_inches="tight")
            print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    print(
        f"Revision experiments: states={disc.n_states}, episodes={EPISODES}, "
        f"horizon={HORIZON}, eval={EVAL_EPISODES}, seeds={SEEDS}"
    )
    run()
