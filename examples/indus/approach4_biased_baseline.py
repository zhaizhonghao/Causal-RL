"""
Approach 4: Biased baseline experiment.
Demonstrates causal hierarchy benefits when the baseline policy has a strong bias.
The baseline is a "broken controller" stuck at full throttle [1, 1, 1] = -61.7.
UCBQ (L2 do) and UCBVI (L3 ctf_do) must learn to correct this through intervention.
"""

import os, sys, time, json

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from indus_scm import IndustrialBenchmarkSCM, IndustrialBenchmarkPCH, IBDiscretiser, ActionDiscretiser
from causal_gym.core import Task
from causal_rl.algo.ctf_do.ucbvi import UCBVI
from causal_rl.algo.ctf_do.ucbq import UCBQ

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BINS_PER_DIM = 2       # 64 discrete states
EPISODES = 1000
HORIZON = 30
DELTA = 0.1
EPSILON = 0.05
SEED = 42
PLAN_SWEEPS = 3

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

disc = IBDiscretiser(bins_per_dim=BINS_PER_DIM)
act_disc = ActionDiscretiser(coarse=False)         # 27 actions for UCBQ
act_disc_c = ActionDiscretiser(coarse=True)         # 8 actions for UCBVI

# The "broken" action — stuck at full throttle
BROKEN_ACTION_IDX = 26  # [1, 1, 1] — worst action (-61.7)
BROKEN_ACTION = act_disc(BROKEN_ACTION_IDX).copy()

print(f"Config: states={disc.n_states}, UCBQ_actions={act_disc.n_actions}, "
      f"UCBVI_actions={act_disc_c.n_actions}")
print(f"Broken baseline: Action {BROKEN_ACTION_IDX} = {BROKEN_ACTION} (mean ~ -61.7)")
print(f"Upper bound (best single action [0,0,0]): ~ -17.0")
print(f"Theoretical improvement ceiling: ~ {(61.7-17.0)/61.7*100:.0f}%")


# ---------------------------------------------------------------------------
# Biased policy: always picks the broken action
# ---------------------------------------------------------------------------
def biased_policy(obs, setpoint=None):
    return BROKEN_ACTION.copy()


# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------
def make_env(learning_regime, noise_std, policy=None):
    """Create env with given noise and optional behavioral policy."""
    return IndustrialBenchmarkPCH(
        task=Task(learning_regime=learning_regime),
        actuator_noise_std=noise_std,
        reward_scale=500.0,
        policy=policy,
    )


# ---------------------------------------------------------------------------
# L1: Biased baseline (see) — stuck using the broken action forever
# ---------------------------------------------------------------------------
def train_biased_baseline(n_episodes, horizon, seed, noise_std):
    env = make_env("see", noise_std, policy=biased_policy)
    env_return = 0.0
    for ep in range(n_episodes):
        env.reset(seed=seed + ep)
        for _ in range(horizon):
            _, r, term, trunc, _ = env.see()
            env_return += r
            if term or trunc:
                break
    env.close()
    return env_return / n_episodes  # roughly constant since policy is deterministic


def evaluate_biased_baseline(noise_std, n_eps=100, horizon=30, seed=999):
    env = make_env("see", noise_std, policy=biased_policy)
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
# L2: UCBQ (do) — learns to intervene and pick better actions
# ---------------------------------------------------------------------------
def train_ucbq(n_episodes, horizon, seed, noise_std):
    env = make_env("do", noise_std)
    agent = UCBQ(n_states=disc.n_states, n_actions=act_disc.n_actions, delta=DELTA)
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


# ---------------------------------------------------------------------------
# L3: UCBVI (ctf_do) — models intention-action gap
# ---------------------------------------------------------------------------
def train_ucbvi(n_episodes, horizon, seed, noise_std):
    env = make_env("do", noise_std)
    agent = UCBVI(
        num_states=disc.n_states, n_actions=act_disc_c.n_actions,
        horizon=horizon, delta=DELTA, epsilon=EPSILON, seed=seed,
    )
    returns = []
    start = time.time()
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_return = 0.0
        agent.plan(num_sweeps=PLAN_SWEEPS)
        for _ in range(horizon):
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
        if (ep + 1) % max(1, n_episodes // 5) == 0:
            print(f"  UCBVI ep {ep+1:4d}/{n_episodes} | return={ep_return:7.1f} | "
                  f"avg50={np.mean(returns[-50:]):7.1f}")
    env.close()
    return {"returns": returns, "agent": agent, "time": time.time() - start}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(agent, act_d, noise_std, mode="ucbq", n_eps=200, horizon=30, seed=999):
    env = make_env("do", noise_std)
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
            obs, r, term, trunc, _ = env.do(lambda o, a=act_d(a_idx): a)
            ep_return += r
            s = disc(obs)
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
        print(f"=== {noise_label.upper()} (noise_std={noise_std}) ===")
        print(f"{'='*60}")

        # Baseline: biased policy via see()
        print("\n--- Biased Baseline L1 (see) ---")
        biased_eval = evaluate_biased_baseline(noise_std)
        print(f"Biased baseline eval: {np.mean(biased_eval):.1f} +/- {np.std(biased_eval):.1f}")

        # UCBQ L2
        print("\n--- UCBQ L2 (do) ---")
        ucbq = train_ucbq(EPISODES, HORIZON, SEED, noise_std)
        eval_ucbq = evaluate(ucbq["agent"], act_disc, noise_std, "ucbq")
        print(f"UCBQ eval: {np.mean(eval_ucbq):.1f} +/- {np.std(eval_ucbq):.1f}")

        # UCBVI L3
        print("\n--- UCBVI L3 (ctf_do) ---")
        ucbvi = train_ucbvi(EPISODES, HORIZON, SEED, noise_std)
        eval_ucbvi = evaluate(ucbvi["agent"], act_disc_c, noise_std, "ucbvi")
        print(f"UCBVI eval: {np.mean(eval_ucbvi):.1f} +/- {np.std(eval_ucbvi):.1f}")

        # Improvement
        base_mean = np.mean(biased_eval)
        imp_ucbq = (np.mean(eval_ucbq) - base_mean) / abs(base_mean) * 100
        imp_ucbvi = (np.mean(eval_ucbvi) - base_mean) / abs(base_mean) * 100
        print(f"\nUCBQ improvement over biased baseline:  {imp_ucbq:+.1f}%")
        print(f"UCBVI improvement over biased baseline: {imp_ucbvi:+.1f}%")

        all_results[noise_label] = {
            "biased_eval": biased_eval,
            "ucbq_train": ucbq["returns"],
            "ucbq_eval": eval_ucbq,
            "ucbvi_train": ucbvi["returns"],
            "ucbvi_eval": eval_ucbvi,
            "ucbq_time": ucbq["time"],
            "ucbvi_time": ucbvi["time"],
        }

    # -------------------------------------------------------------------
    # Plot
    # -------------------------------------------------------------------
    def ma(data, w=30):
        if len(data) < w:
            return np.array([np.mean(data)] * len(data))
        return np.convolve(data, np.ones(w) / w, mode="valid")

    fig, axes = plt.subplots(2, 3, figsize=(20, 11))

    for row, (noise_label, noise_std) in enumerate([("clean", 0.0), ("noisy", 0.15)]):
        r = all_results[noise_label]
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

        # Bar chart: improvement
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
    figpath = os.path.join(OUTPUT_DIR, "approach4_biased_baseline.png")
    plt.savefig(figpath, bbox_inches="tight")
    print(f"\nSaved: {figpath}")

    # -------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------
    print(f"\n{'='*80}")
    print(f"{'Setting':8s} | {'Method':18s} | {'Eval Mean':>10s} | {'Eval Std':>10s} | {'vs Biased':>10s}")
    print(f"{'='*80}")
    for nl in ["clean", "noisy"]:
        r = all_results[nl]
        base_mean = np.mean(r["biased_eval"])
        for method, key, name in [
            ("biased_eval", "biased_eval", "Biased L1 (see)"),
            ("ucbq_eval", "ucbq_eval", "UCBQ L2 (do)"),
            ("ucbvi_eval", "ucbvi_eval", "UCBVI L3 (ctf_do)"),
        ]:
            ev = r[key]
            imp = (np.mean(ev) - base_mean) / abs(base_mean) * 100
            print(f"{nl:8s} | {name:18s} | {np.mean(ev):8.1f} | {np.std(ev):8.1f} | {imp:+8.1f}%")

    # Save JSON
    with open(os.path.join(OUTPUT_DIR, "approach4_biased.json"), "w") as f:
        json.dump({
            "config": {
                "broken_action_idx": BROKEN_ACTION_IDX,
                "broken_action": BROKEN_ACTION.tolist(),
                "broken_action_eval_mean": float(np.mean(all_results["clean"]["biased_eval"])),
                "best_single_action_eval_mean": -17.0,
            },
            "clean": {
                "biased_eval_mean": float(np.mean(all_results["clean"]["biased_eval"])),
                "biased_eval_std": float(np.std(all_results["clean"]["biased_eval"])),
                "ucbq_eval_mean": float(np.mean(all_results["clean"]["ucbq_eval"])),
                "ucbq_eval_std": float(np.std(all_results["clean"]["ucbq_eval"])),
                "ucbvi_eval_mean": float(np.mean(all_results["clean"]["ucbvi_eval"])),
                "ucbvi_eval_std": float(np.std(all_results["clean"]["ucbvi_eval"])),
            },
            "noisy": {
                "biased_eval_mean": float(np.mean(all_results["noisy"]["biased_eval"])),
                "biased_eval_std": float(np.std(all_results["noisy"]["biased_eval"])),
                "ucbq_eval_mean": float(np.mean(all_results["noisy"]["ucbq_eval"])),
                "ucbq_eval_std": float(np.std(all_results["noisy"]["ucbq_eval"])),
                "ucbvi_eval_mean": float(np.mean(all_results["noisy"]["ucbvi_eval"])),
                "ucbvi_eval_std": float(np.std(all_results["noisy"]["ucbvi_eval"])),
            },
        }, f, indent=2)

    print("Done!")
