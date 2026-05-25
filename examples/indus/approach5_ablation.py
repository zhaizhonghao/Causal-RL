"""
Multi-seed validation: run ablation across 3 seeds to get error bars.
Tests L2 (UCBQ) and L3 (UCBVI) vs biased baseline at 3 noise levels × 3 seeds.
"""

import os, sys, time, json

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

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

SEEDS = [42, 123, 456]
NOISE_LEVELS = [0.0, 0.1, 0.2]

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

disc = IBDiscretiser(bins_per_dim=BINS_PER_DIM)
act_disc = ActionDiscretiser(coarse=False)     # 27 actions
act_disc_c = ActionDiscretiser(coarse=True)     # 8 actions
BROKEN = act_disc(26)  # [1, 1, 1]


def biased_policy(obs, sp=None):
    return BROKEN.copy()


def make_env(learning_regime, noise_std):
    return IndustrialBenchmarkPCH(
        task=Task(learning_regime=learning_regime),
        actuator_noise_std=noise_std, reward_scale=500.0,
        policy=biased_policy if learning_regime == "see" else None,
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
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
            obs_next, r, term, trunc, info = env.do(lambda o, a=act_disc(a_idx): a)
            s_next = disc(obs_next)
            agent.update(s, act_disc.to_idx(info.get("executed_action", act_disc(a_idx))), r, s_next)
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
            x_int = np.argmax(agent.V[s, :])
            a_idx = agent.act(s, x_int)
            intended = act_disc_c(a_idx)
            obs_next, r, term, trunc, info = env.do(lambda o, a=intended: a)
            s_next = disc(obs_next)
            actual_idx = act_disc_c.to_idx(info.get("executed_action", intended))
            agent.update(s, x_int, actual_idx, r, s_next)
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


def evaluate_biased(noise_std, n_eps=200, seed=999):
    env = make_env("see", noise_std)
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    all_data = {}  # all_data[noise][seed] = {biased, ucbq, ucbvi}

    for noise_std in NOISE_LEVELS:
        all_data[noise_std] = {}
        # Biased baseline is seed-invariant (deterministic policy), eval once per noise
        biased_eval = evaluate_biased(noise_std)
        print(f"\nNoise={noise_std:.1f}: Biased baseline = {np.mean(biased_eval):.1f} +/- {np.std(biased_eval):.1f}")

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

    # -------------------------------------------------------------------
    # Aggregate across seeds
    # -------------------------------------------------------------------
    summary = {}
    for noise_std in NOISE_LEVELS:
        biased_means = [np.mean(all_data[noise_std][s]["biased_eval"]) for s in SEEDS]
        l2_means = [np.mean(all_data[noise_std][s]["ucbq_eval"]) for s in SEEDS]
        l3_means = [np.mean(all_data[noise_std][s]["ucbvi_eval"]) for s in SEEDS]
        l2_stds = [np.std(all_data[noise_std][s]["ucbq_eval"]) for s in SEEDS]
        l3_stds = [np.std(all_data[noise_std][s]["ucbvi_eval"]) for s in SEEDS]

        # T-test: is L3 significantly different from L2?
        # Pool eval returns across seeds
        l2_all = np.concatenate([all_data[noise_std][s]["ucbq_eval"] for s in SEEDS])
        l3_all = np.concatenate([all_data[noise_std][s]["ucbvi_eval"] for s in SEEDS])
        t_stat, p_val = stats.ttest_ind(l3_all, l2_all)

        summary[noise_std] = {
            "biased_mean": np.mean(biased_means),
            "l2_mean_of_means": np.mean(l2_means),
            "l2_std_of_means": np.std(l2_means),  # across seeds
            "l3_mean_of_means": np.mean(l3_means),
            "l3_std_of_means": np.std(l3_means),  # across seeds
            "l2_avg_within_std": np.mean(l2_stds),
            "l3_avg_within_std": np.mean(l3_stds),
            "t_stat": float(t_stat),
            "p_value": float(p_val),
            "l3_better": bool(np.mean(l3_means) > np.mean(l2_means)),
            "sig_at_05": bool(p_val < 0.05),
        }
        print(f"\nNoise={noise_std:.1f}: L2={summary[noise_std]['l2_mean_of_means']:.2f}±{summary[noise_std]['l2_std_of_means']:.2f}, "
              f"L3={summary[noise_std]['l3_mean_of_means']:.2f}±{summary[noise_std]['l3_std_of_means']:.2f}, "
              f"p={p_val:.4f} {'*' if p_val < 0.05 else 'ns'}")

    # -------------------------------------------------------------------
    # Plot
    # -------------------------------------------------------------------
    noises = list(NOISE_LEVELS)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # Panel 1: Performance vs noise with seed error bars
    ax = axes[0, 0]
    for noise_std in NOISE_LEVELS:
        s = summary[noise_std]
        l2_seeds = [np.mean(all_data[noise_std][sd]["ucbq_eval"]) for sd in SEEDS]
        l3_seeds = [np.mean(all_data[noise_std][sd]["ucbvi_eval"]) for sd in SEEDS]
        biased_seeds = [np.mean(all_data[noise_std][sd]["biased_eval"]) for sd in SEEDS]

        # Plot individual seed results as small points
        for val in l2_seeds:
            ax.scatter(noise_std, val, color="steelblue", alpha=0.5, s=30, zorder=5)
        for val in l3_seeds:
            ax.scatter(noise_std, val, color="darkorange", alpha=0.5, s=30, zorder=5)

    # Main lines (mean of seed means)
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

    # Panel 2: Improvement with significance stars
    ax = axes[0, 1]
    x_idx = np.arange(len(noises))
    w = 0.35
    l2_imps = [(summary[n]["l2_mean_of_means"] - summary[n]["biased_mean"]) / abs(summary[n]["biased_mean"]) * 100 for n in noises]
    l3_imps = [(summary[n]["l3_mean_of_means"] - summary[n]["biased_mean"]) / abs(summary[n]["biased_mean"]) * 100 for n in noises]
    bars1 = ax.bar(x_idx - w/2, l2_imps, w, color="steelblue", alpha=0.8, label="L2 (do)")
    bars2 = ax.bar(x_idx + w/2, l3_imps, w, color="darkorange", alpha=0.8, label="L3 (ctf_do)")
    # Significance stars
    for i, noise_std in enumerate(NOISE_LEVELS):
        if summary[noise_std]["sig_at_05"]:
            ax.text(i, max(l2_imps[i], l3_imps[i]) + 2, "*", ha="center", fontsize=18, fontweight="bold")
        else:
            ax.text(i, max(l2_imps[i], l3_imps[i]) + 2, "ns", ha="center", fontsize=9, color="gray")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{n:.1f}" for n in noises])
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
        ax.scatter(np.ones(len(SEEDS)) * noise_std + jitter, gaps, color=["green" if g > 0 else "red" for g in gaps],
                   alpha=0.7, s=60, zorder=5)
        mean_gap = np.mean(gaps)
        ax.scatter(noise_std, mean_gap, color="black", s=120, marker="_", linewidth=3, zorder=6)
    ax.axhline(y=0, color="gray", linestyle="-", linewidth=1)
    ax.set_xlabel("Actuator Noise Std"); ax.set_ylabel("L3 - L2 Gap (per seed)")
    ax.set_title("L3 vs L2: Positive = L3 Better"); ax.grid(alpha=0.3, axis="y")

    # Panel 4: Convergence curves (last noise level, all seeds)
    ax = axes[1, 1]
    noise_for_curve = NOISE_LEVELS[-1]
    colors = plt.cm.tab10(np.linspace(0, 1, len(SEEDS)))

    def ma(d, w=50):
        if len(d) < w: return np.array([np.mean(d)] * len(d))
        return np.convolve(d, np.ones(w)/w, mode="valid")

    for si, seed in enumerate(SEEDS):
        l2_data = all_data[noise_for_curve][seed]["ucbq_train"]
        l3_data = all_data[noise_for_curve][seed]["ucbvi_train"]
        ax.plot(ma(np.array(l2_data)), color=colors[si], linewidth=1.5, alpha=0.5, linestyle="--")
        ax.plot(ma(np.array(l3_data)), color=colors[si], linewidth=1.5, alpha=0.5, linestyle="-")
    # Dummy lines for legend
    ax.plot([], [], color="gray", linestyle="--", linewidth=2, label="L2 UCBQ")
    ax.plot([], [], color="gray", linestyle="-", linewidth=2, label="L3 UCBVI")
    ax.axhline(y=summary[noise_for_curve]["biased_mean"], color="crimson", linestyle=":", linewidth=2, label="Biased L1")
    ax.set_xlabel("Episode"); ax.set_ylabel(f"Return (50-ep MA)")
    ax.set_title(f"Training Curves (noise={noise_for_curve}, {len(SEEDS)} seeds)")
    ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    figpath = os.path.join(OUTPUT_DIR, "approach5_multiseed.png")
    plt.savefig(figpath, bbox_inches="tight")
    print(f"\nSaved: {figpath}")

    # -------------------------------------------------------------------
    # Summary table
    # -------------------------------------------------------------------
    print(f"\n{'='*100}")
    print(f"Multi-Seed Summary: L2 vs L3 across {len(SEEDS)} seeds")
    print(f"{'='*100}")
    print(f"{'Noise':>6s} | {'Biased':>8s} | {'L2 mean±across':>16s} | {'L3 mean±across':>16s} | {'L3-L2':>8s} | {'p-val':>8s} | {'Sig?':>6s}")
    print(f"{'='*100}")
    for noise_std in NOISE_LEVELS:
        s = summary[noise_std]
        gap = s["l3_mean_of_means"] - s["l2_mean_of_means"]
        print(f"{noise_std:5.2f} | {s['biased_mean']:6.1f} | "
              f"{s['l2_mean_of_means']:5.1f} ±{s['l2_std_of_means']:.1f} (across) | "
              f"{s['l3_mean_of_means']:5.1f} ±{s['l3_std_of_means']:.1f} (across) | "
              f"{gap:+6.2f} | {s['p_value']:7.4f} | {'*' if s['sig_at_05'] else 'ns'}")

    # Overall significance
    all_l2 = np.concatenate([np.concatenate([all_data[n][s]["ucbq_eval"] for s in SEEDS]) for n in NOISE_LEVELS])
    all_l3 = np.concatenate([np.concatenate([all_data[n][s]["ucbvi_eval"] for s in SEEDS]) for n in NOISE_LEVELS])
    overall_t, overall_p = stats.ttest_ind(all_l3, all_l2)
    print(f"\nOverall (all noise levels pooled): L3 vs L2, t={overall_t:.3f}, p={overall_p:.4f} {'*' if overall_p < 0.05 else 'ns'}")
    print(f"L3 mean = {np.mean(all_l3):.2f}, L2 mean = {np.mean(all_l2):.2f}, L3-L2 = {np.mean(all_l3)-np.mean(all_l2):.2f}")

    # Save
    with open(os.path.join(OUTPUT_DIR, "approach5_multiseed.json"), "w") as f:
        json.dump({
            "config": {"seeds": SEEDS, "noise_levels": NOISE_LEVELS,
                       "episodes": EPISODES, "horizon": HORIZON, "bins": BINS_PER_DIM},
            "summary": {str(k): v for k, v in summary.items()},
            "overall": {"t_stat": float(overall_t), "p_value": float(overall_p),
                        "l3_mean": float(np.mean(all_l3)), "l2_mean": float(np.mean(all_l2))},
        }, f, indent=2)

    print("Done!")
