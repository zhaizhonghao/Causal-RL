"""
Causal RL on the Siemens Industrial Benchmark — Experiment Script

Compares three causal regimes under two settings:
  1. Clean (no actuator noise): ideal setting
  2. Noisy (actuator noise std=0.15): realistic industrial setting

Methods:
  - Observational (see): random behavior policy baseline
  - Interventional (do): UCBQ with forced actions
  - Counterfactual (ctf_do): UCBVI with intention-action reasoning

Usage:
    KMP_DUPLICATE_LIB_OK=TRUE python examples/indus/run_experiment.py
"""

import os, sys, time, json

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from indus_scm import (
    IndustrialBenchmarkSCM,
    IndustrialBenchmarkPCH,
    IBDiscretiser,
    ActionDiscretiser,
)
from causal_gym.core import Task
from causal_rl.algo.ctf_do.ucbvi import UCBVI
from causal_rl.algo.ctf_do.ucbq import UCBQ

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BINS_PER_DIM = 2       # 2^6 = 64 discrete states
EPISODES = 1000
HORIZON = 30
DELTA = 0.1
EPSILON = 0.05
SEED = 42
PLAN_SWEEPS = 3

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

disc = IBDiscretiser(bins_per_dim=BINS_PER_DIM)
act_disc = ActionDiscretiser(coarse=False)    # 27 actions for UCBQ
act_disc_coarse = ActionDiscretiser(coarse=True)  # 8 actions for UCBVI

print(f"Config: states={disc.n_states}, UCBQ_actions={act_disc.n_actions}, "
      f"UCBVI_actions={act_disc_coarse.n_actions}, "
      f"episodes={EPISODES}, horizon={HORIZON}")


# ---------------------------------------------------------------------------
# Training with configurable noise
# ---------------------------------------------------------------------------
def make_env(learning_regime, noise_std, act_disc=None):
    """Create an env with the given noise level.

    If act_disc is provided, the SCM's behavior policy uses those discrete actions
    for a fair comparison between see() and do() regimes.
    """
    policy = None
    if act_disc is not None:
        def _discrete_policy(obs, sp):
            return act_disc(np.random.randint(act_disc.n_actions))
        policy = _discrete_policy
    return IndustrialBenchmarkPCH(
        task=Task(learning_regime=learning_regime),
        actuator_noise_std=noise_std,
        policy=policy,
    )


def train_behavioral_baseline(n_episodes, horizon, seed, noise_std, act_disc):
    env = make_env("see", noise_std, act_disc)
    returns = []
    for ep in range(n_episodes):
        env.reset(seed=seed + ep)
        ep_return = 0.0
        for _ in range(horizon):
            _, r, term, trunc, _ = env.see()
            ep_return += r
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return returns


def train_ucbq(n_episodes, horizon, delta, seed, noise_std, disc, act_disc):
    env = make_env("do", noise_std, act_disc)
    agent = UCBQ(n_states=disc.n_states, n_actions=act_disc.n_actions, delta=delta)
    returns = []
    start = time.time()
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_return = 0.0
        for _ in range(horizon):
            a_idx = agent.act(s)
            intended = act_disc(a_idx)
            obs_next, r, term, trunc, info = env.do(lambda o, a=intended: a)
            executed = info.get("executed_action", intended)
            exec_idx = act_disc.to_idx(executed)
            s_next = disc(obs_next)
            agent.update(s, exec_idx, r, s_next)
            ep_return += r
            s = s_next
            if term or trunc:
                break
        returns.append(ep_return)
        if (ep + 1) % max(1, n_episodes // 5) == 0:
            print(f"  UCBQ  ep {ep+1:4d}/{n_episodes} | return={ep_return:7.1f} | "
                  f"avg50={np.mean(returns[-50:]):7.1f}")
    env.close()
    return {"returns": returns, "agent": agent, "time": time.time() - start}


def train_ucbvi(n_episodes, horizon, delta, epsilon, seed, noise_std, disc, act_disc, plan_sweeps):
    env = make_env("do", noise_std, act_disc)
    agent = UCBVI(
        num_states=disc.n_states, n_actions=act_disc.n_actions,
        horizon=horizon, delta=delta, epsilon=epsilon, seed=seed,
    )
    returns = []
    start = time.time()
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_return = 0.0
        agent.plan(num_sweeps=plan_sweeps)
        for _ in range(horizon):
            x_intended = np.argmax(agent.V[s, :])
            a_idx = agent.act(s, x_intended)
            intended = act_disc(a_idx)
            obs_next, r, term, trunc, info = env.do(lambda o, a=intended: a)
            s_next = disc(obs_next)
            actual = info.get("executed_action", intended)
            actual_idx = act_disc.to_idx(actual)
            agent.update(s, x_intended, actual_idx, r, s_next)
            ep_return += r
            s = s_next
            if term or trunc:
                break
        returns.append(ep_return)
        if (ep + 1) % max(1, n_episodes // 5) == 0:
            print(f"  UCBVI ep {ep+1:4d}/{n_episodes} | return={ep_return:7.1f} | "
                  f"avg50={np.mean(returns[-50:]):7.1f}")
    env.close()
    return {"returns": returns, "agent": agent, "time": time.time() - start}


# ---------------------------------------------------------------------------
# Evaluation (same noise during eval as training)
# ---------------------------------------------------------------------------
def evaluate_policy(agent, disc, act_disc, noise_std, mode="ucbq", n_eps=100, horizon=30, seed=999):
    env = make_env("do", noise_std, act_disc)
    returns = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_return = 0.0
        for _ in range(horizon):
            if mode == "ucbvi":
                x_int = np.argmax(agent.V[s, :])
                a_idx = int(np.argmax(agent.Q[s, x_int]))
            else:
                a_idx = int(np.argmax(agent.Q[s]))
            intended = act_disc(a_idx)
            obs, r, term, trunc, _ = env.do(lambda o, a=intended: a)
            ep_return += r
            s = disc(obs)
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return returns


def evaluate_behavioral(noise_std, act_disc, n_eps=100, horizon=30, seed=999):
    env = make_env("see", noise_std, act_disc)
    returns = []
    for ep in range(n_eps):
        env.reset(seed=seed + ep)
        ep_return = 0.0
        for _ in range(horizon):
            _, r, term, trunc, _ = env.see()
            ep_return += r
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return returns


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    all_results = {}

    for noise_label, noise_std in [("clean", 0.0), ("noisy", 0.15)]:
        print(f"\n{'='*60}")
        print(f"=== Setting: {noise_label.upper()} (actuator_noise_std={noise_std}) ===")
        print(f"{'='*60}")

        # 1. Baseline (uses discrete random actions from act_disc for fair comparison)
        print("\n--- Behavioral Baseline (see) ---")
        t0 = time.time()
        baseline = train_behavioral_baseline(EPISODES, HORIZON, SEED, noise_std, act_disc)
        print(f"Done in {time.time()-t0:.1f}s | Mean: {np.mean(baseline):.1f}")

        # 2. UCBQ
        print("\n--- UCBQ Training (do) ---")
        ucbq = train_ucbq(EPISODES, HORIZON, DELTA, SEED, noise_std, disc, act_disc)
        print(f"Done in {ucbq['time']:.1f}s | Mean: {np.mean(ucbq['returns']):.1f}")

        # 3. UCBVI (uses coarse actions: 8 instead of 27)
        print("\n--- UCBVI Training (ctf_do) ---")
        ucbvi = train_ucbvi(EPISODES, HORIZON, DELTA, EPSILON, SEED, noise_std, disc, act_disc_coarse, PLAN_SWEEPS)
        print(f"Done in {ucbvi['time']:.1f}s | Mean: {np.mean(ucbvi['returns']):.1f}")

        # Evaluation
        print("\n--- Evaluation (100 episodes, greedy) ---")
        eval_baseline = evaluate_behavioral(noise_std, act_disc)
        eval_ucbq = evaluate_policy(ucbq["agent"], disc, act_disc, noise_std, "ucbq")
        eval_ucbvi = evaluate_policy(ucbvi["agent"], disc, act_disc_coarse, noise_std, "ucbvi")

        for name, ev in [
            ("Behavioral (see)", eval_baseline),
            ("UCBQ (do)", eval_ucbq),
            ("UCBVI (ctf_do)", eval_ucbvi),
        ]:
            print(f"  {name:25s}: {np.mean(ev):8.1f} +/- {np.std(ev):6.1f}  (max: {np.max(ev):8.1f})")

        all_results[noise_label] = {
            "baseline": baseline,
            "ucbq": ucbq,
            "ucbvi": ucbvi,
            "eval_baseline": eval_baseline,
            "eval_ucbq": eval_ucbq,
            "eval_ucbvi": eval_ucbvi,
        }

    # -------------------------------------------------------------------
    # Combined plots
    # -------------------------------------------------------------------
    def moving_average(data, window=20):
        if len(data) < window:
            return np.array([np.mean(data)] * len(data))
        return np.convolve(data, np.ones(window) / window, mode="valid")

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    for row, (noise_label, noise_std) in enumerate([("clean", 0.0), ("noisy", 0.15)]):
        res = all_results[noise_label]
        title_suffix = f" [{noise_label}]"

        # Raw returns
        ax = axes[row, 0]
        ax.plot(res["baseline"], alpha=0.25, color="gray", label="Behavioral (see)")
        ax.plot(res["ucbq"]["returns"], alpha=0.25, color="steelblue", label="UCBQ (do)")
        ax.plot(res["ucbvi"]["returns"], alpha=0.25, color="darkorange", label="UCBVI (ctf_do)")
        ax.set_xlabel("Episode"); ax.set_ylabel("Return")
        ax.set_title(f"Raw Returns{title_suffix}"); ax.legend(fontsize=7); ax.grid(alpha=0.3)

        # Smoothed
        ax = axes[row, 1]
        w = 30
        for data, color, label in [
            (res["baseline"], "gray", "Behavioral"),
            (res["ucbq"]["returns"], "steelblue", "UCBQ"),
            (res["ucbvi"]["returns"], "darkorange", "UCBVI"),
        ]:
            ax.plot(moving_average(np.array(data), w), color=color, linewidth=2, label=label)
        ax.set_xlabel("Episode"); ax.set_ylabel(f"Return ({w}-ep MA)")
        ax.set_title(f"Smoothed Returns{title_suffix}"); ax.legend(fontsize=7); ax.grid(alpha=0.3)

        # Eval boxplot
        ax = axes[row, 2]
        datasets = [res["eval_baseline"], res["eval_ucbq"], res["eval_ucbvi"]]
        labels = ["Behavioral\n(see)", "UCBQ\n(do)", "UCBVI\n(ctf_do)"]
        colors = ["gray", "steelblue", "darkorange"]
        bp = ax.boxplot(datasets, tick_labels=labels, patch_artist=True, widths=0.4)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color); patch.set_alpha(0.6)
        for i, (data, color) in enumerate(zip(datasets, colors)):
            jitter = np.random.normal(0, 0.04, size=len(data))
            ax.scatter(np.ones(len(data)) * (i + 1) + jitter, data, alpha=0.25, color=color, s=6)
        ax.set_ylabel("Episode Return")
        ax.set_title(f"Evaluation Distribution{title_suffix}"); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    figpath = os.path.join(OUTPUT_DIR, "experiment_results.png")
    plt.savefig(figpath, bbox_inches="tight")
    print(f"\nSaved figure: {figpath}")

    # -------------------------------------------------------------------
    # Summary table
    # -------------------------------------------------------------------
    print(f"\n{'='*80}")
    print(f"{'Setting':8s} | {'Method':20s} | {'Train Mean':>12s} | {'Eval Mean':>12s} | {'Eval Std':>10s} | {'Time':>8s}")
    print(f"{'='*80}")
    for noise_label in ["clean", "noisy"]:
        res = all_results[noise_label]
        for name, mode in [("Behavioral (see)", "baseline"), ("UCBQ (do)", "ucbq"), ("UCBVI (ctf_do)", "ucbvi")]:
            train_mean = np.mean(res[mode] if mode == "baseline" else res[mode]["returns"])
            eval_key = f"eval_{mode}" if mode != "baseline" else "eval_baseline"
            eval_mean = np.mean(res[eval_key])
            eval_std = np.std(res[eval_key])
            train_time = 0 if mode == "baseline" else res[mode]["time"]
            print(f"{noise_label:8s} | {name:20s} | {train_mean:10.1f} | {eval_mean:10.1f} | {eval_std:8.1f} | {train_time:6.1f}s")
    print(f"{'='*80}")

    # Save JSON
    json_results = {
        "config": {"episodes": EPISODES, "horizon": HORIZON, "bins_per_dim": BINS_PER_DIM,
                    "n_states": disc.n_states, "n_actions": act_disc.n_actions},
        "clean": {
            "baseline_eval_mean": float(np.mean(all_results["clean"]["eval_baseline"])),
            "baseline_eval_std": float(np.std(all_results["clean"]["eval_baseline"])),
            "ucbq_eval_mean": float(np.mean(all_results["clean"]["eval_ucbq"])),
            "ucbq_eval_std": float(np.std(all_results["clean"]["eval_ucbq"])),
            "ucbvi_eval_mean": float(np.mean(all_results["clean"]["eval_ucbvi"])),
            "ucbvi_eval_std": float(np.std(all_results["clean"]["eval_ucbvi"])),
        },
        "noisy": {
            "baseline_eval_mean": float(np.mean(all_results["noisy"]["eval_baseline"])),
            "baseline_eval_std": float(np.std(all_results["noisy"]["eval_baseline"])),
            "ucbq_eval_mean": float(np.mean(all_results["noisy"]["eval_ucbq"])),
            "ucbq_eval_std": float(np.std(all_results["noisy"]["eval_ucbq"])),
            "ucbvi_eval_mean": float(np.mean(all_results["noisy"]["eval_ucbvi"])),
            "ucbvi_eval_std": float(np.std(all_results["noisy"]["eval_ucbvi"])),
        },
    }
    with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
        json.dump(json_results, f, indent=2)
    print(f"\nSaved results: {os.path.join(OUTPUT_DIR, 'results.json')}")
    print("\nDone!")
