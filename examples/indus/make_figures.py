"""
Generate all 4 paper figures as vector PDFs.
Re-runs training/eval as needed and saves both PDF (vector) and PNG to paper/figures/.
"""
import os, sys, json, time, copy
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from indus_scm import IndustrialBenchmarkPCH, IBDiscretiser, ActionDiscretiser
from causal_gym.core import Task
from causal_rl.algo.ctf_do.ucbvi import UCBVI
from causal_rl.algo.ctf_do.ucbq import UCBQ

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BINS_PER_DIM = 2
EPISODES = 1000
HORIZON = 30
DELTA = 0.1
EPSILON = 0.05
PLAN_SWEEPS = 3

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
PAPER_FIG_DIR = os.path.join(os.path.dirname(__file__), "../../paper/figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PAPER_FIG_DIR, exist_ok=True)

disc = IBDiscretiser(bins_per_dim=BINS_PER_DIM)
act_disc = ActionDiscretiser(coarse=False)    # 27 actions
act_disc_c = ActionDiscretiser(coarse=True)    # 8 actions
BROKEN_ACTION_IDX = 26
BROKEN_ACTION = act_disc(BROKEN_ACTION_IDX).copy()

print(f"States: {disc.n_states}, UCBQ actions: {act_disc.n_actions}, UCBVI actions: {act_disc_c.n_actions}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def biased_policy(obs, setpoint=None):
    return BROKEN_ACTION.copy()


def make_env(learning_regime, noise_std, policy=None):
    return IndustrialBenchmarkPCH(
        task=Task(learning_regime=learning_regime),
        actuator_noise_std=noise_std,
        reward_scale=500.0,
        policy=policy,
    )


def ma(data, w=30):
    if len(data) < w:
        return np.array([np.mean(data)] * len(data))
    return np.convolve(data, np.ones(w) / w, mode="valid")


# ---------------------------------------------------------------------------
# Training routines
# ---------------------------------------------------------------------------
def evaluate_biased(noise_std, n_eps=200, seed=999):
    env = make_env("see", noise_std, policy=biased_policy)
    returns = []
    for ep in range(n_eps):
        env.reset(seed=seed + ep)
        ep_return = 0.0
        for _ in range(HORIZON):
            _, r, term, trunc, _ = env.see()
            ep_return += r
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return returns


def train_ucbq(noise_std, seed):
    env = make_env("do", noise_std)
    agent = UCBQ(n_states=disc.n_states, n_actions=act_disc.n_actions, delta=DELTA)
    returns = []
    for ep in range(EPISODES):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_return = 0.0
        for _ in range(HORIZON):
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
    env.close()
    return {"returns": returns, "agent": agent}


def train_ucbvi(noise_std, seed):
    env = make_env("do", noise_std)
    agent = UCBVI(
        num_states=disc.n_states, n_actions=act_disc_c.n_actions,
        horizon=HORIZON, delta=DELTA, epsilon=EPSILON, seed=seed,
    )
    returns = []
    for ep in range(EPISODES):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_return = 0.0
        agent.plan(num_sweeps=PLAN_SWEEPS)
        for _ in range(HORIZON):
            x_intended = np.argmax(agent.V[s, :])
            a_idx = agent.act(s, x_intended)
            intended = act_disc_c(a_idx)
            obs_next, r, term, trunc, info = env.do(lambda o, a=intended: a)
            s_next = disc(obs_next)
            actual = info.get("executed_action", intended)
            actual_idx = act_disc_c.to_idx(actual)
            agent.update(s, x_intended, actual_idx, r, s_next)
            ep_return += r
            s = s_next
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return {"returns": returns, "agent": agent}


def evaluate(agent, act_d, noise_std, mode="ucbq", n_eps=200, seed=999):
    env = make_env("do", noise_std)
    returns = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_return = 0.0
        for _ in range(HORIZON):
            if mode == "ucbvi":
                x_int = np.argmax(agent.V[s, :])
                a_idx = int(np.argmax(agent.Q[s, x_int]))
            else:
                a_idx = int(np.argmax(agent.Q[s]))
            obs, r, term, trunc, _ = env.do(lambda o, a=act_d(a_idx): a)
            ep_return += r
            s = disc(obs)
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return returns


def collect_actions(agent_l2, agent_l3, noise_std, n_eps=200, seed=999):
    """Collect action distributions from greedy evaluation."""
    l1_actions, l2_actions, l3_actions = [], [], []
    env = make_env("do", noise_std)
    for ep in range(n_eps):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        for _ in range(HORIZON):
            l1_actions.append(26)  # biased always action 26
            l2_actions.append(int(np.argmax(agent_l2.Q[s])))
            x_int = np.argmax(agent_l3.V[s, :])
            l3_actions.append(int(np.argmax(agent_l3.Q[s, x_int])))
            obs, r, term, trunc, _ = env.do(
                lambda o, a=act_disc(int(np.argmax(agent_l2.Q[s]))): a
            )
            s = disc(obs)
            if term or trunc:
                break
    env.close()
    return {"l1": l1_actions, "l2": l2_actions, "l3": l3_actions}


# ===================================================================
# FIGURE 1: Biased Baseline — Causal Hierarchy Comparison
# ===================================================================
def make_fig1():
    print("\n" + "=" * 60)
    print("FIGURE 1: Biased Baseline")
    print("=" * 60)
    results = {}
    for noise_label, noise_std in [("clean", 0.0), ("noisy", 0.15)]:
        print(f"\n--- {noise_label.upper()} (noise={noise_std}) ---")
        biased_eval = evaluate_biased(noise_std)
        print(f"  Biased baseline: {np.mean(biased_eval):.1f} +/- {np.std(biased_eval):.1f}")

        print("  Training UCBQ...")
        ucbq = train_ucbq(noise_std, SEED)
        eval_ucbq = evaluate(ucbq["agent"], act_disc, noise_std, "ucbq")
        print(f"  UCBQ eval: {np.mean(eval_ucbq):.1f} +/- {np.std(eval_ucbq):.1f}")

        print("  Training UCBVI...")
        ucbvi = train_ucbvi(noise_std, SEED)
        eval_ucbvi = evaluate(ucbvi["agent"], act_disc_c, noise_std, "ucbvi")
        print(f"  UCBVI eval: {np.mean(eval_ucbvi):.1f} +/- {np.std(eval_ucbvi):.1f}")

        base_mean = np.mean(biased_eval)
        print(f"  L2 improvement: {(np.mean(eval_ucbq)-base_mean)/abs(base_mean)*100:+.1f}%")
        print(f"  L3 improvement: {(np.mean(eval_ucbvi)-base_mean)/abs(base_mean)*100:+.1f}%")

        results[noise_label] = {
            "biased_eval": biased_eval,
            "ucbq_train": ucbq["returns"],
            "ucbq_eval": eval_ucbq,
            "ucbvi_train": ucbvi["returns"],
            "ucbvi_eval": eval_ucbvi,
        }

    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    for row, (noise_label, noise_std) in enumerate([("clean", 0.0), ("noisy", 0.15)]):
        r = results[noise_label]
        base_mean = np.mean(r["biased_eval"])
        suffix = f" [{noise_label}]"

        # Training curves
        ax = axes[row, 0]
        ax.axhline(y=base_mean, color="red", linestyle="--", linewidth=2,
                   label=f"Biased baseline L1 (see): {base_mean:.1f}")
        ax.axhline(y=-17.0, color="green", linestyle=":", linewidth=1.5,
                   label="Best single action [0,0,0]: -17.0")
        ax.plot(ma(np.array(r["ucbq_train"])), color="steelblue", linewidth=2, label="UCBQ L2 (do)")
        ax.plot(ma(np.array(r["ucbvi_train"])), color="darkorange", linewidth=2, label="UCBVI L3 (ctf_do)")
        ax.set_xlabel("Episode"); ax.set_ylabel(f"Return ({30}-ep MA)")
        ax.set_title(f"Training — Correcting the Broken Controller{suffix}")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)

        # Eval boxplot
        ax = axes[row, 1]
        datasets = [r["biased_eval"], r["ucbq_eval"], r["ucbvi_eval"]]
        labels = ["Biased L1\n(see)", "UCBQ L2\n(do)", "UCBVI L3\n(ctf_do)"]
        colors = ["crimson", "steelblue", "darkorange"]
        bp = ax.boxplot(datasets, tick_labels=labels, patch_artist=True, widths=0.4)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color); patch.set_alpha(0.6)
        for i, (data, color) in enumerate(zip(datasets, colors)):
            jitter = np.random.normal(0, 0.04, size=len(data))
            ax.scatter(np.ones(len(data)) * (i + 1) + jitter, data, alpha=0.2, color=color, s=6)
        ax.set_ylabel("Episode Return"); ax.set_title(f"Evaluation: Causal Hierarchy{suffix}")
        ax.grid(alpha=0.3, axis="y")

        # Bar chart
        ax = axes[row, 2]
        means = [np.mean(d) for d in datasets]
        stds = [np.std(d) for d in datasets]
        base = means[0]
        improvements = [(m - base) / abs(base) * 100 for m in means]
        bar_colors = ["crimson", "steelblue", "darkorange"]
        bars = ax.bar(["L1: see\n(biased)", "L2: do\n(UCBQ)", "L3: ctf_do\n(UCBVI)"],
                       means, color=bar_colors, alpha=0.7, edgecolor="white")
        ax.errorbar(range(3), means, yerr=stds, fmt="none", color="black", capsize=8, linewidth=2)
        ax.set_ylabel("Mean Return"); ax.set_title(f"Performance by Causal Level{suffix}")
        ax.grid(alpha=0.3, axis="y")
        for bar, mean, imp in zip(bars, means, improvements):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{mean:.1f}\n({imp:+.0f}%)", ha="center", fontweight="bold", fontsize=9)

    plt.tight_layout()
    for fmt in ["pdf", "png"]:
        path = os.path.join(PAPER_FIG_DIR, f"fig1_biased_baseline.{fmt}")
        plt.savefig(path, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close()
    return results


# ===================================================================
# FIGURE 2: Multi-Seed Validation
# ===================================================================
SEEDS = [42, 123, 456]
NOISE_LEVELS = [0.0, 0.1, 0.2]
SEED = 42  # default seed for single-seed runs


def make_fig2():
    print("\n" + "=" * 60)
    print("FIGURE 2: Multi-Seed Validation")
    print("=" * 60)

    all_data = {}
    for noise_std in NOISE_LEVELS:
        all_data[noise_std] = {}
        biased_eval = evaluate_biased(noise_std)
        print(f"\nNoise={noise_std:.1f}: Biased baseline = {np.mean(biased_eval):.1f}")

        for seed in SEEDS:
            print(f"  Seed={seed}: ", end="", flush=True)
            t0 = time.time()
            ucbq_res = train_ucbq(noise_std, seed)
            ucbq_eval = evaluate(ucbq_res["agent"], act_disc, noise_std, "ucbq")
            ucbvi_res = train_ucbvi(noise_std, seed)
            ucbvi_eval = evaluate(ucbvi_res["agent"], act_disc_c, noise_std, "ucbvi")
            elapsed = time.time() - t0
            all_data[noise_std][seed] = {
                "biased_eval": biased_eval,
                "ucbq_eval": ucbq_eval,
                "ucbvi_eval": ucbvi_eval,
                "ucbq_train": ucbq_res["returns"],
                "ucbvi_train": ucbvi_res["returns"],
                "time": elapsed,
            }
            print(f"L2={np.mean(ucbq_eval):.1f}, L3={np.mean(ucbvi_eval):.1f} ({elapsed:.0f}s)")

    # Aggregate
    summary = {}
    for noise_std in NOISE_LEVELS:
        l2_means = [np.mean(all_data[noise_std][s]["ucbq_eval"]) for s in SEEDS]
        l3_means = [np.mean(all_data[noise_std][s]["ucbvi_eval"]) for s in SEEDS]
        biased_means = [np.mean(all_data[noise_std][s]["biased_eval"]) for s in SEEDS]
        summary[noise_std] = {
            "biased_mean": np.mean(biased_means),
            "l2_mean_of_means": np.mean(l2_means),
            "l2_std_of_means": np.std(l2_means),
            "l3_mean_of_means": np.mean(l3_means),
            "l3_std_of_means": np.std(l3_means),
        }

    # Plot
    noises = list(NOISE_LEVELS)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # Panel 1: Performance vs noise with seed scatter
    ax = axes[0, 0]
    for noise_std in NOISE_LEVELS:
        for sd in SEEDS:
            l2m = np.mean(all_data[noise_std][sd]["ucbq_eval"])
            l3m = np.mean(all_data[noise_std][sd]["ucbvi_eval"])
            ax.scatter(noise_std, l2m, color="steelblue", alpha=0.5, s=30, zorder=5)
            ax.scatter(noise_std, l3m, color="darkorange", alpha=0.5, s=30, zorder=5)
    x = np.array(noises)
    l2_line = [summary[n]["l2_mean_of_means"] for n in noises]
    l3_line = [summary[n]["l3_mean_of_means"] for n in noises]
    biased_line = [summary[n]["biased_mean"] for n in noises]
    l2_err = [summary[n]["l2_std_of_means"] for n in noises]
    l3_err = [summary[n]["l3_std_of_means"] for n in noises]
    ax.fill_between(x, [m - s for m, s in zip(l2_line, l2_err)],
                    [m + s for m, s in zip(l2_line, l2_err)], alpha=0.15, color="steelblue")
    ax.fill_between(x, [m - s for m, s in zip(l3_line, l3_err)],
                    [m + s for m, s in zip(l3_line, l3_err)], alpha=0.15, color="darkorange")
    ax.plot(x, biased_line, "o-", color="crimson", linewidth=2, markersize=10, label="L1: Biased (see)")
    ax.plot(x, l2_line, "s-", color="steelblue", linewidth=2, markersize=10, label="L2: UCBQ (do)")
    ax.plot(x, l3_line, "D-", color="darkorange", linewidth=2, markersize=10, label="L3: UCBVI (ctf_do)")
    ax.set_xlabel("Actuator Noise Std"); ax.set_ylabel("Mean Eval Return")
    ax.set_title(f"Multi-Seed Validation ({len(SEEDS)} seeds, mean ± across-seed std)")
    ax.legend(); ax.grid(alpha=0.3)

    # Panel 2: Improvement with significance
    ax = axes[0, 1]
    x_idx = np.arange(len(noises))
    w = 0.35
    from scipy import stats
    l2_imps = [(summary[n]["l2_mean_of_means"] - summary[n]["biased_mean"]) / abs(summary[n]["biased_mean"]) * 100 for n in noises]
    l3_imps = [(summary[n]["l3_mean_of_means"] - summary[n]["biased_mean"]) / abs(summary[n]["biased_mean"]) * 100 for n in noises]
    bars1 = ax.bar(x_idx - w/2, l2_imps, w, color="steelblue", alpha=0.8, label="L2 (do)")
    bars2 = ax.bar(x_idx + w/2, l3_imps, w, color="darkorange", alpha=0.8, label="L3 (ctf_do)")
    for i, noise_std in enumerate(NOISE_LEVELS):
        l2_all = np.concatenate([all_data[noise_std][s]["ucbq_eval"] for s in SEEDS])
        l3_all = np.concatenate([all_data[noise_std][s]["ucbvi_eval"] for s in SEEDS])
        _, p_val = stats.ttest_ind(l3_all, l2_all)
        if p_val < 0.05:
            ax.text(i, max(l2_imps[i], l3_imps[i]) + 2, "*", ha="center", fontsize=18, fontweight="bold")
        else:
            ax.text(i, max(l2_imps[i], l3_imps[i]) + 2, "ns", ha="center", fontsize=9, color="gray")
    ax.set_xticks(x_idx); ax.set_xticklabels([f"{n:.1f}" for n in noises])
    ax.set_xlabel("Actuator Noise Std"); ax.set_ylabel("Improvement over Biased Baseline (%)")
    ax.set_title("Improvement with Significance (t-test: * = p<0.05)")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    for bar, imp in zip(bars1, l2_imps):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f"{imp:.0f}%", ha="center", fontsize=8)
    for bar, imp in zip(bars2, l3_imps):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f"{imp:.0f}%", ha="center", fontsize=8)

    # Panel 3: L3 - L2 gap per seed
    ax = axes[1, 0]
    for i, noise_std in enumerate(NOISE_LEVELS):
        gaps = []
        for seed in SEEDS:
            l2m = np.mean(all_data[noise_std][seed]["ucbq_eval"])
            l3m = np.mean(all_data[noise_std][seed]["ucbvi_eval"])
            gaps.append(l3m - l2m)
        jitter = np.random.normal(0, 0.02, size=len(SEEDS))
        ax.scatter(np.ones(len(SEEDS)) * noise_std + jitter, gaps,
                   color=["green" if g > 0 else "red" for g in gaps],
                   alpha=0.7, s=60, zorder=5)
        mean_gap = np.mean(gaps)
        ax.scatter(noise_std, mean_gap, color="black", s=120, marker="_", linewidth=3, zorder=6)
    ax.axhline(y=0, color="gray", linestyle="-", linewidth=1)
    ax.set_xlabel("Actuator Noise Std"); ax.set_ylabel("L3 - L2 Gap (per seed)")
    ax.set_title("L3 vs L2: Positive = L3 Better"); ax.grid(alpha=0.3, axis="y")

    # Panel 4: Training curves
    ax = axes[1, 1]
    noise_for_curve = NOISE_LEVELS[-1]
    colors = plt.cm.tab10(np.linspace(0, 1, len(SEEDS)))
    for si, seed in enumerate(SEEDS):
        l2_data = all_data[noise_for_curve][seed]["ucbq_train"]
        l3_data = all_data[noise_for_curve][seed]["ucbvi_train"]
        ax.plot(ma(np.array(l2_data), 50), color=colors[si], linewidth=1.5, alpha=0.5, linestyle="--")
        ax.plot(ma(np.array(l3_data), 50), color=colors[si], linewidth=1.5, alpha=0.5, linestyle="-")
    ax.plot([], [], color="gray", linestyle="--", linewidth=2, label="L2 UCBQ")
    ax.plot([], [], color="gray", linestyle="-", linewidth=2, label="L3 UCBVI")
    ax.axhline(y=summary[noise_for_curve]["biased_mean"], color="crimson", linestyle=":", linewidth=2, label="Biased L1")
    ax.set_xlabel("Episode"); ax.set_ylabel(f"Return (50-ep MA)")
    ax.set_title(f"Training Curves (noise={noise_for_curve}, {len(SEEDS)} seeds)")
    ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    for fmt in ["pdf", "png"]:
        path = os.path.join(PAPER_FIG_DIR, f"fig2_multiseed.{fmt}")
        plt.savefig(path, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close()
    return all_data


# ===================================================================
# FIGURE 3: Noise Ablation
# ===================================================================
def make_fig3():
    """
    Generate noise ablation figure from single-seed sweep data.
    Uses approach5_ablation.json if available, otherwise runs sweep.
    """
    print("\n" + "=" * 60)
    print("FIGURE 3: Noise Ablation")
    print("=" * 60)

    json_path = os.path.join(OUTPUT_DIR, "approach5_ablation.json")
    NOISE_SWEEP = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]

    if os.path.exists(json_path):
        print(f"Loading existing data from {json_path}")
        with open(json_path) as f:
            saved = json.load(f)
        noise_data = {}
        for ns in NOISE_SWEEP:
            key = f"noise_{ns:.2f}"
            if key in saved:
                noise_data[ns] = saved[key]
        if len(noise_data) < len(NOISE_SWEEP):
            print("Missing some noise levels, will re-run missing ones")
    else:
        noise_data = {}

    # Re-run missing noise levels
    need_run = [ns for ns in NOISE_SWEEP if ns not in noise_data]
    if need_run:
        print(f"Running sweep for: {need_run}")
        for ns in need_run:
            print(f"  noise={ns:.2f}...")
            biased_eval = evaluate_biased(ns)
            ucbq = train_ucbq(ns, SEED)
            eval_ucbq = evaluate(ucbq["agent"], act_disc, ns, "ucbq")
            ucbvi = train_ucbvi(ns, SEED)
            eval_ucbvi = evaluate(ucbvi["agent"], act_disc_c, ns, "ucbvi")
            base_mean = np.mean(biased_eval)
            noise_data[ns] = {
                "noise_std": ns,
                "biased_mean": float(np.mean(biased_eval)),
                "biased_std": float(np.std(biased_eval)),
                "ucbq_mean": float(np.mean(eval_ucbq)),
                "ucbq_std": float(np.std(eval_ucbq)),
                "ucbvi_mean": float(np.mean(eval_ucbvi)),
                "ucbvi_std": float(np.std(eval_ucbvi)),
                "l2_improvement": float((np.mean(eval_ucbq) - base_mean) / abs(base_mean) * 100),
                "l3_improvement": float((np.mean(eval_ucbvi) - base_mean) / abs(base_mean) * 100),
            }

    # Sort by noise level
    noises = sorted(noise_data.keys())
    biased_means = [noise_data[n]["biased_mean"] for n in noises]
    l2_means = [noise_data[n]["ucbq_mean"] for n in noises]
    l3_means = [noise_data[n]["ucbvi_mean"] for n in noises]
    l2_stds = [noise_data[n]["ucbq_std"] for n in noises]
    l3_stds = [noise_data[n]["ucbvi_std"] for n in noises]
    l2_imps = [(noise_data[n]["ucbq_mean"] - noise_data[n]["biased_mean"])
               / abs(noise_data[n]["biased_mean"]) * 100 for n in noises]
    l3_imps = [(noise_data[n]["ucbvi_mean"] - noise_data[n]["biased_mean"])
               / abs(noise_data[n]["biased_mean"]) * 100 for n in noises]
    l3_l2_gap = [l3_means[i] - l2_means[i] for i in range(len(noises))]

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # Panel 1: Mean return vs noise
    ax = axes[0, 0]
    ax.fill_between(noises, [m - s for m, s in zip(l2_means, l2_stds)],
                    [m + s for m, s in zip(l2_means, l2_stds)], alpha=0.2, color="steelblue")
    ax.fill_between(noises, [m - s for m, s in zip(l3_means, l3_stds)],
                    [m + s for m, s in zip(l3_means, l3_stds)], alpha=0.2, color="darkorange")
    ax.plot(noises, biased_means, "o-", color="crimson", linewidth=2, markersize=8, label="L1: Biased (see)")
    ax.plot(noises, l2_means, "s-", color="steelblue", linewidth=2, markersize=8, label="L2: UCBQ (do)")
    ax.plot(noises, l3_means, "D-", color="darkorange", linewidth=2, markersize=8, label="L3: UCBVI (ctf_do)")
    ax.set_xlabel(r"Actuator Noise Std ($\sigma_\eta$)"); ax.set_ylabel("Mean Evaluation Return")
    ax.set_title("Performance vs Actuator Noise")
    ax.legend(); ax.grid(alpha=0.3)

    # Panel 2: Improvement percentage
    ax = axes[0, 1]
    ax.plot(noises, l2_imps, "s-", color="steelblue", linewidth=2, markersize=8, label="L2 (do)")
    ax.plot(noises, l3_imps, "D-", color="darkorange", linewidth=2, markersize=8, label="L3 (ctf_do)")
    ax.set_xlabel(r"Actuator Noise Std ($\sigma_\eta$)")
    ax.set_ylabel("Improvement over Biased Baseline (%)")
    ax.set_title("Percentage Improvement vs Noise")
    ax.legend(); ax.grid(alpha=0.3)

    # Panel 3: Std dev vs noise
    ax = axes[1, 0]
    ax.plot(noises, [noise_data[n]["biased_std"] for n in noises], "o-", color="crimson",
            linewidth=2, markersize=8, label="L1: Biased (see)")
    ax.plot(noises, l2_stds, "s-", color="steelblue", linewidth=2, markersize=8, label="L2: UCBQ (do)")
    ax.plot(noises, l3_stds, "D-", color="darkorange", linewidth=2, markersize=8, label="L3: UCBVI (ctf_do)")
    ax.set_xlabel(r"Actuator Noise Std ($\sigma_\eta$)"); ax.set_ylabel("Evaluation Return Std Dev")
    ax.set_title("Decision Stability vs Noise")
    ax.legend(); ax.grid(alpha=0.3)

    # Panel 4: L3-L2 gap
    ax = axes[1, 1]
    colors_gap = ["darkorange" if g > 0 else "steelblue" for g in l3_l2_gap]
    ax.bar(noises, l3_l2_gap, width=0.03, color=colors_gap, alpha=0.7, edgecolor="white")
    ax.axhline(y=0, color="gray", linestyle="-", linewidth=1)
    ax.set_xlabel(r"Actuator Noise Std ($\sigma_\eta$)"); ax.set_ylabel("L3 - L2 Gap")
    ax.set_title("L3 vs L2 Gap (positive = L3 better)")
    ax.grid(alpha=0.3, axis="y")
    for i, (ns, gap) in enumerate(zip(noises, l3_l2_gap)):
        ax.text(ns, gap + (0.3 if gap >= 0 else -0.8), f"{gap:+.1f}",
                ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    for fmt in ["pdf", "png"]:
        path = os.path.join(PAPER_FIG_DIR, f"fig3_noise_ablation.{fmt}")
        plt.savefig(path, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close()
    return noise_data


# ===================================================================
# FIGURE 4: Action Distribution
# ===================================================================
def make_fig4():
    """Generate action distribution figure (requires trained agents)."""
    print("\n" + "=" * 60)
    print("FIGURE 4: Action Distribution")
    print("=" * 60)

    all_actions = {}
    for noise_std in [0.0, 0.15]:
        print(f"\nTraining agents at noise={noise_std}...")

        # UCBQ L2
        ucbq = train_ucbq(noise_std, SEED)
        eval_ucbq = evaluate(ucbq["agent"], act_disc, noise_std, "ucbq")
        print(f"  UCBQ eval: {np.mean(eval_ucbq):.1f} +/- {np.std(eval_ucbq):.1f}")

        # UCBVI L3
        ucbvi = train_ucbvi(noise_std, SEED)
        eval_ucbvi = evaluate(ucbvi["agent"], act_disc_c, noise_std, "ucbvi")
        print(f"  UCBVI eval: {np.mean(eval_ucbvi):.1f} +/- {np.std(eval_ucbvi):.1f}")

        # Collect actions
        actions = collect_actions(ucbq["agent"], ucbvi["agent"], noise_std)
        all_actions[noise_std] = actions
        print(f"  L1 unique actions: {len(set(actions['l1']))}")
        print(f"  L2 unique actions: {len(set(actions['l2']))}")
        print(f"  L3 unique actions: {len(set(actions['l3']))}")

    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(22, 12))
    for row, (noise_std, label) in enumerate([(0.0, "Clean"), (0.15, "Noisy")]):
        actions = all_actions[noise_std]

        # L1
        ax = axes[row, 0]
        ax.hist(actions["l1"], bins=np.arange(28)-0.5, color="crimson", alpha=0.7, edgecolor="white")
        ax.set_xlabel("Action Index"); ax.set_ylabel("Count")
        ax.set_title(f"L1: Biased Policy [{label}] — 100% Action 26 [1,1,1]")
        ax.set_xticks([0, 13, 26])
        ax.set_xticklabels(["0\n[-1,-1,-1]", "13\n[0,0,0]", "26\n[1,1,1]"])
        ax.grid(alpha=0.3, axis="y")

        # L2
        ax = axes[row, 1]
        counts = np.bincount(actions["l2"], minlength=27)
        colors_l2 = ["crimson" if i == 26 else "steelblue" if counts[i] > 0 else "lightgray"
                     for i in range(27)]
        ax.bar(range(27), counts, color=colors_l2, alpha=0.7, edgecolor="white")
        ax.set_xlabel("Action Index"); ax.set_ylabel("Count")
        top_actions = np.argsort(counts)[-5:]
        ax.set_title(f"L2: UCBQ (do) [{label}] — learned to avoid action 26\n"
                     f"Top actions: {list(top_actions)}")
        ax.set_xticks([0, 13, 26])
        ax.set_xticklabels(["0\n[-1,-1,-1]", "13\n[0,0,0]", "26\n[1,1,1]"])
        ax.grid(alpha=0.3, axis="y")

        # L3
        ax = axes[row, 2]
        counts_l3 = np.bincount(actions["l3"], minlength=8)
        l3_labels = [f"{i}\n{act_disc_c(i)}" for i in range(8)]
        colors_l3 = ["darkorange" if counts_l3[i] > 0 else "lightgray" for i in range(8)]
        ax.bar(range(8), counts_l3, color=colors_l3, alpha=0.7, edgecolor="white")
        ax.set_xlabel("Coarse Action Index"); ax.set_ylabel("Count")
        ax.set_title(f"L3: UCBVI (ctf_do) [{label}] — {len(set(actions['l3']))} unique coarse actions")
        ax.set_xticks(range(8))
        ax.set_xticklabels(l3_labels, fontsize=7)
        ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    for fmt in ["pdf", "png"]:
        path = os.path.join(PAPER_FIG_DIR, f"fig4_action_distribution.{fmt}")
        plt.savefig(path, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close()

    # Summary
    for noise_std, label in [(0.0, "Clean"), (0.15, "Noisy")]:
        a = all_actions[noise_std]
        l2_counts = np.bincount(a["l2"], minlength=27)
        l3_counts = np.bincount(a["l3"], minlength=8)
        print(f"\n[{label}] Action distribution:")
        print(f"  L2: {np.count_nonzero(l2_counts)}/27 actions used, action 26 used {l2_counts[26]} times")
        print(f"  L3: {np.count_nonzero(l3_counts)}/8 actions, distribution: {l3_counts}")

    return all_actions


# ===================================================================
# Main
# ===================================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate paper figures as vector PDFs")
    parser.add_argument("--fig", type=int, nargs="+", default=[1, 2, 3, 4],
                        help="Which figures to generate (default: all)")
    parser.add_argument("--skip-training", action="store_true",
                        help="Skip training; use existing JSON data only")
    args = parser.parse_args()

    print(f"Will generate figures: {args.fig}")
    print(f"Output directory: {PAPER_FIG_DIR}")
    print(f"Skip training: {args.skip_training}")

    if args.skip_training:
        # Use existing JSON data for figures that support it
        if 3 in args.fig:
            make_fig3()
        print("Skipping training-dependent figures (1, 2, 4)")
    else:
        if 1 in args.fig:
            make_fig1()
        if 2 in args.fig:
            make_fig2()
        if 3 in args.fig:
            make_fig3()
        if 4 in args.fig:
            make_fig4()

    print("\nDone! All figures saved to:", PAPER_FIG_DIR)
