"""
Generate additional figures for the revised paper:
  - fig6: L3 Failure Diagnosis (tuple coverage, Bellman residual, planning ablation, intention)
  - fig7: Seed-level variability comparison
  - fig8: Training curves (requires running training)
  - fig9: Method comparison across degradations
"""

import json
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.titlesize": 11,
    "figure.titleweight": "bold",
    "font.family": "sans-serif",
})
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
PAPER_FIG_DIR = Path(__file__).resolve().parents[2] / "paper" / "figures"
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-friendly palette (Wong, Nature Methods 2011)
CBLUE = "#0072B2"
CORANGE = "#D55E00"
CGREEN = "#009E73"
CSKY = "#56B4E9"
CYELLOW = "#F0E442"
CGREY = "#999999"
CVERMILLION = "#D55E00"

METHOD_COLORS = {
    "L1 degraded":       CVERMILLION,
    "Random do":         CGREY,
    "Q-learning L2-8":   CSKY,
    "UCB-Q L2-8":        CBLUE,
    "UCB-VI L3-8":       CYELLOW,
    "UCB-Q L2-27":       CGREEN,
}

DEG_LABELS = {
    "stuck_max":   "Stuck max [1,1,1]",
    "partial_sat": "Partial sat. [1,-1,1]",
    "state_bias":  "State-dependent bias",
}

METHOD_LABELS = {
    "L1 degraded":       "L1\nDegraded",
    "Random do":         "Random\ndo",
    "Q-learning L2-8":   "Q-learn\nL2-8",
    "UCB-Q L2-8":        "UCB-Q\nL2-8",
    "UCB-VI L3-8":       "UCB-VI\nL3-8",
    "UCB-Q L2-27":       "UCB-Q\nL2-27",
}


def load_json(name):
    return json.loads((OUTPUT_DIR / name).read_text())


def make_fig6_l3_diagnostics():
    """Figure 6: L3 Failure Diagnosis."""
    data = load_json("l3_diagnostics.json")
    diag = data["diagnostics"]
    ablation = data["planning_ablation"]

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.5))
    ((ax1, ax2), (ax3, ax4)) = axes

    # (a) Tuple coverage
    seeds = [d["seed"] for d in diag]
    coverages = [d["tuple_coverage_pct"] for d in diag]
    n_visited = [d["unique_tuples_visited"] for d in diag]
    total = diag[0]["total_possible_tuples"]

    x = np.arange(len(seeds))
    ax1.bar(x, coverages, color=CBLUE, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Seed {s}" for s in seeds])
    ax1.set_ylabel("Tuple coverage (%)")
    ax1.set_title("(a) 3D Q-table coverage")
    ax1.axhline(y=100 * total / total, color=CGREY, linestyle="--", alpha=0.3, linewidth=0.5)
    for i, (c, v) in enumerate(zip(coverages, n_visited)):
        ax1.text(i, c + 0.15, f"{v}/{total}", ha="center", fontsize=7, color="black")
    ax1.set_ylim(0, max(coverages) * 1.25)

    # (b) Bellman residual convergence
    for d in diag:
        ax2.plot(["Initial\n(eps 1-10)", "Final\n(eps 791-800)"],
                 [d["mean_bellman_residual_first10"], d["mean_bellman_residual_last10"]],
                 "o-", color=CBLUE, alpha=0.7, markersize=6, linewidth=1.5,
                 label=f"Seed {d['seed']}")
    ax2.set_ylabel("Max Bellman residual")
    ax2.set_title("(b) Planning convergence")
    ax2.set_yscale("log")
    ax2.grid(axis="y", alpha=0.2)
    ax2.legend(loc="upper right")

    # (c) Planning sweep ablation
    sweep_vals = [1, 3, 10]
    for sw in sweep_vals:
        group = [d for d in ablation if d["num_sweeps"] == sw]
        evals = [d["eval_mean"] for d in group]
        ax3.scatter(np.full(len(evals), sw), evals, s=40, color=CBLUE, alpha=0.7,
                   zorder=3, edgecolors="white", linewidths=0.5)
    l1_eval = -21.51
    ax3.axhline(y=l1_eval, color=CVERMILLION, linestyle="--", alpha=0.5, linewidth=1,
                label=f"L1 degraded ({l1_eval:.1f})")
    ax3.set_xticks(sweep_vals)
    ax3.set_xlabel("Number of planning sweeps")
    ax3.set_ylabel("Eval mean return")
    ax3.set_title("(c) Planning sweep ablation")
    ax3.legend()
    ax3.grid(axis="y", alpha=0.2)

    # (d) Intention distribution
    x_int_dist = np.array(diag[0]["x_int_distribution"])
    ax4.bar(range(len(x_int_dist)), x_int_dist, color=CORANGE, alpha=0.85,
            edgecolor="white", linewidth=0.5)
    ax4.set_xlabel("$x_{int}$ index (degraded controller action)")
    ax4.set_ylabel("Visit count")
    ax4.set_title(f"(d) Intention $x_{{\\rm int}}$ distribution\n"
                  f"(entropy = {diag[0]['intention_entropy_bits']:.1f} bits "
                  f"/ max {diag[0]['max_possible_entropy']:.1f})")

    fig.suptitle("L3 failure diagnosis (stuck-maximum degradation, $\\sigma_\\eta=0$)",
                 y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ["pdf", "png"]:
        path = PAPER_FIG_DIR / f"fig6_l3_diagnostics.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print(f"Wrote {path}")
    plt.close(fig)


def make_fig7_seed_variability():
    """Figure 7: Seed-level variability."""
    data = load_json("revision_results.json")
    raw = data["raw"]

    methods = ["L1 degraded", "Random do", "Q-learning L2-8", "UCB-Q L2-8", "UCB-VI L3-8"]
    degradations = ["stuck_max", "partial_sat", "state_bias"]
    noise_levels = sorted(set(item["noise"] for item in raw))

    fig, axes = plt.subplots(len(degradations), len(noise_levels),
                             figsize=(8, 6.5), sharey=False)

    for i, deg in enumerate(degradations):
        for j, noise in enumerate(noise_levels):
            ax = axes[i, j]
            all_seeds = sorted(set(item["seed"] for item in raw
                                   if item["degradation"] == deg and item["noise"] == noise))

            for mi, method in enumerate(methods):
                vals = []
                for seed in all_seeds:
                    items = [item["eval_mean"] for item in raw
                             if item["degradation"] == deg
                             and item["noise"] == noise
                             and item["seed"] == seed
                             and item["method"] == method]
                    if items:
                        vals.append(items[0])

                if vals:
                    rng = np.random.default_rng(42 + mi)
                    x_jitter = np.full(len(vals), mi) + rng.uniform(-0.15, 0.15, len(vals))
                    ax.scatter(x_jitter, vals, s=30, color=METHOD_COLORS[method],
                              alpha=0.75, zorder=3, edgecolors="white", linewidths=0.5,
                              label=METHOD_LABELS[method].replace("\n", " ")
                              if i == 0 and j == 0 else "")

                    mean_val = np.mean(vals)
                    ax.plot([mi - 0.25, mi + 0.25], [mean_val, mean_val],
                           color=METHOD_COLORS[method], linewidth=2.5, alpha=0.9, zorder=4)

            ax.set_title(f"{DEG_LABELS[deg]}, $\\sigma_\\eta={noise}$")
            ax.set_xticks(range(len(methods)))
            if i == len(degradations) - 1:
                ax.set_xticklabels([METHOD_LABELS[m] for m in methods], fontsize=6)
            else:
                ax.set_xticklabels([])
            ax.grid(axis="y", alpha=0.2)
            if j == 0:
                ax.set_ylabel("Eval mean return")

    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=METHOD_COLORS[m],
                          markersize=8, label=METHOD_LABELS[m].replace("\n", " "))
               for m in methods]
    fig.legend(handles=handles, loc="upper center", ncol=len(methods),
              bbox_to_anchor=(0.5, 0.97), frameon=False)

    fig.suptitle("Seed-level variability across methods (5 seeds, mean shown as horizontal bar)",
                 y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ["pdf", "png"]:
        path = PAPER_FIG_DIR / f"fig7_seed_variability.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print(f"Wrote {path}")
    plt.close(fig)


def make_fig8_training_curves():
    """Figure 8: Training curves — run quick training for one condition."""
    from causal_gym.core import Task
    from causal_rl.algo.ctf_do.ucbq import UCBQ
    from causal_rl.algo.ctf_do.ucbvi import UCBVI
    from indus_scm import ActionDiscretiser, IBDiscretiser, IndustrialBenchmarkPCH

    BINS = 2; EP = 800; HOR = 30; SEED = 42; NOISE = 0.0
    disc = IBDiscretiser(bins_per_dim=BINS)
    act8 = ActionDiscretiser(coarse=True)

    def stuck_max(obs, setpoint=None):
        return np.array([1.0, 1.0, 1.0], dtype=np.float32)

    class EQL:
        def __init__(self, S, A, eps=0.1, seed=0):
            self.A = A; self.eps = eps
            self.rng = np.random.default_rng(seed)
            self.Q = np.zeros((S, A)); self.N = np.ones((S, A))
        def act(self, s):
            if self.rng.random() < self.eps:
                return int(self.rng.integers(self.A))
            return int(np.argmax(self.Q[s]))
        def update(self, s, a, r, sn):
            self.N[s, a] += 1.0
            alpha = 1.0 / self.N[s, a]
            self.Q[s, a] = (1 - alpha) * self.Q[s, a] + alpha * (r + np.max(self.Q[sn]))

    results = {}

    # UCB-Q L2
    print("Training UCB-Q L2 ...", flush=True)
    env = IndustrialBenchmarkPCH(task=Task("do"), actuator_noise_std=NOISE,
                                 reward_scale=500.0, policy=stuck_max)
    agent = UCBQ(n_states=disc.n_states, n_actions=act8.n_actions, delta=0.1)
    ucbq_returns = []
    for ep in range(EP):
        obs, _ = env.reset(seed=SEED + ep); s = disc(obs); ep_r = 0.0
        for _ in range(HOR):
            a_idx = agent.act(s); intended = act8(a_idx)
            obs_next, r, term, trunc, info = env.do(lambda o, a=intended: a)
            s_next = disc(obs_next)
            exec_idx = act8.to_idx(info.get("executed_action", intended))
            agent.update(s, exec_idx, r, s_next); ep_r += r; s = s_next
            if term or trunc: break
        ucbq_returns.append(ep_r)
    env.close()
    results["UCB-Q L2-8"] = ucbq_returns

    # Q-learning L2
    print("Training Q-learning L2 ...", flush=True)
    env = IndustrialBenchmarkPCH(task=Task("do"), actuator_noise_std=NOISE,
                                 reward_scale=500.0, policy=stuck_max)
    agent = EQL(disc.n_states, act8.n_actions, eps=0.1, seed=SEED)
    q_returns = []
    for ep in range(EP):
        obs, _ = env.reset(seed=SEED + ep); s = disc(obs); ep_r = 0.0
        for _ in range(HOR):
            a_idx = agent.act(s); intended = act8(a_idx)
            obs_next, r, term, trunc, info = env.do(lambda o, a=intended: a)
            s_next = disc(obs_next)
            exec_idx = act8.to_idx(info.get("executed_action", intended))
            agent.update(s, exec_idx, r, s_next); ep_r += r; s = s_next
            if term or trunc: break
        q_returns.append(ep_r)
    env.close()
    results["Q-learning L2-8"] = q_returns

    # UCB-VI L3
    print("Training UCB-VI L3 ...", flush=True)
    env = IndustrialBenchmarkPCH(task=Task("ctf_do"), actuator_noise_std=NOISE,
                                 reward_scale=500.0, policy=stuck_max)
    agent = UCBVI(num_states=disc.n_states, n_actions=act8.n_actions, horizon=HOR,
                  delta=0.1, epsilon=0.05, seed=SEED)
    ucbvi_returns = []
    for ep in range(EP):
        obs, _ = env.reset(seed=SEED + ep); s = disc(obs); ep_r = 0.0
        agent.plan(num_sweeps=3)
        for _ in range(HOR):
            chosen = {}
            def policy(o, intuition):
                x_idx = act8.to_idx(intuition)
                a_idx = agent.act(s, x_idx)
                chosen["x_idx"] = x_idx; chosen["a_idx"] = a_idx
                return act8(a_idx)
            obs_next, r, term, trunc, info = env.ctf_do(policy)
            s_next = disc(obs_next)
            intended = act8(chosen["a_idx"])
            exec_idx = act8.to_idx(info.get("executed_action", intended))
            agent.update(s, chosen["x_idx"], exec_idx, r, s_next)
            ep_r += r; s = s_next
            if term or trunc: break
        ucbvi_returns.append(ep_r)
    env.close()
    results["UCB-VI L3-8"] = ucbvi_returns

    # L1 degraded eval
    print("Evaluating L1 degraded ...", flush=True)
    env = IndustrialBenchmarkPCH(task=Task("see"), actuator_noise_std=NOISE,
                                 reward_scale=500.0, policy=stuck_max)
    l1_returns = []
    for ep in range(120):
        env.reset(seed=10000 + ep); ep_r = 0.0
        for _ in range(HOR):
            _, r, term, trunc, _ = env.see(); ep_r += r
            if term or trunc: break
        l1_returns.append(ep_r)
    env.close()

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5))
    colors = {"UCB-Q L2-8": CBLUE, "Q-learning L2-8": CSKY, "UCB-VI L3-8": CYELLOW}

    def smooth(y, window=20):
        y = np.array(y)
        return np.convolve(y, np.ones(window)/window, mode="valid") if len(y) >= window else y

    for method, returns in results.items():
        x = np.arange(1, len(returns) + 1)
        ax1.plot(x, returns, alpha=0.15, linewidth=0.5, color=colors[method])
        sm = smooth(returns, 20)
        ax1.plot(np.arange(1, len(sm) + 1), sm, color=colors[method], linewidth=2, label=method)

    l1_mean = np.mean(l1_returns)
    ax1.axhline(y=l1_mean, color=CVERMILLION, linestyle="--", linewidth=1.2,
                alpha=0.7, label=f"L1 degraded (mean={l1_mean:.1f})")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Episode return")
    ax1.set_title("(a) Training curves (smoothed, window=20)")
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.2)

    # Right panel
    positions = [0, 1, 2, 3]
    labels = ["L1\ndegraded", "Q-learning\nL2-8", "UCB-Q\nL2-8", "UCB-VI\nL3-8"]
    box_data = [
        l1_returns,
        results["Q-learning L2-8"][-100:],
        results["UCB-Q L2-8"][-100:],
        results["UCB-VI L3-8"][-100:],
    ]
    box_colors = [CVERMILLION, CSKY, CBLUE, CYELLOW]
    bp = ax2.boxplot(box_data, positions=positions, patch_artist=True, widths=0.4, showfliers=False)
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c); patch.set_alpha(0.7)
    for pos, dv in zip(positions, box_data):
        rng = np.random.default_rng(42)
        xj = np.full(len(dv), pos) + rng.uniform(-0.08, 0.08, len(dv))
        ax2.scatter(xj, dv, s=8, color="black", alpha=0.3, zorder=3)
    ax2.set_xticks(positions)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Return (last 100 episodes)")
    ax2.set_title("(b) Final performance distribution")
    ax2.grid(axis="y", alpha=0.2)

    fig.suptitle("Training dynamics (stuck-maximum degradation, $\\sigma_\\eta=0$, seed=42)",
                 y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ["pdf", "png"]:
        path = PAPER_FIG_DIR / f"fig8_training_curves.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print(f"Wrote {path}")
    plt.close(fig)


def make_fig9_method_comparison():
    """Figure 9: Method comparison across degradation types."""
    data = load_json("revision_results.json")
    summary = data["summary"]

    methods = ["L1 degraded", "Random do", "Q-learning L2-8", "UCB-Q L2-8", "UCB-VI L3-8"]
    degradations = ["stuck_max", "partial_sat", "state_bias"]
    noise_levels = [0.0, 0.15]

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharey=True)

    for nj, noise in enumerate(noise_levels):
        ax = axes[nj]
        x = np.arange(len(degradations))
        width = 0.15

        for mi, method in enumerate(methods):
            vals = []
            for deg in degradations:
                row = next((r for r in summary
                          if r["degradation"] == deg and r["noise"] == noise
                          and r["method"] == method), None)
                vals.append(row["mean"] if row else 0)

            offset = (mi - len(methods)/2 + 0.5) * width
            ax.bar(x + offset, vals, width * 0.9, color=METHOD_COLORS[method],
                  alpha=0.85, edgecolor="white", linewidth=0.5,
                  label=METHOD_LABELS[method].replace("\n", " ") if nj == 0 else "")

        ax.set_title(f"$\\sigma_\\eta={noise}$")
        ax.set_xticks(x)
        ax.set_xticklabels([DEG_LABELS[d] for d in degradations], fontsize=8, rotation=15)
        ax.grid(axis="y", alpha=0.2)
        if nj == 0:
            ax.set_ylabel("Mean return")

    fig.legend(loc="upper center", ncol=len(methods),
              bbox_to_anchor=(0.5, 0.97), frameon=False)
    fig.suptitle("Method comparison across degradation types", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ["pdf", "png"]:
        path = PAPER_FIG_DIR / f"fig9_method_comparison.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    print("Generating additional figures...")
    make_fig6_l3_diagnostics()
    make_fig7_seed_variability()
    make_fig8_training_curves()
    make_fig9_method_comparison()
    print("Done.")
