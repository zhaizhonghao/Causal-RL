"""
Approach 3: CartPoleWind with actuator noise — clear causal hierarchy comparison.
Shows the benefit of L2 (do) and L3 (ctf_do) over L1 (see) on a simpler environment.
"""

import os, sys, time, json

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from causal_gym.envs.cartpole_wind import CartPoleWindPCH
from causal_gym.core import Task
from causal_rl.algo.ctf_do.ucbvi import UCBVI
from causal_rl.algo.ctf_do.ucbq import UCBQ

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
EPISODES = 1000
HORIZON = 200
DELTA = 0.1
EPSILON = 0.1
SEED = 42
PLAN_SWEEPS = None  # default (H sweeps)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Discretiser for CartPole (4D continuous -> bins^4 discrete)
# ---------------------------------------------------------------------------
class CartPoleDiscretiser:
    def __init__(self, bins_per_dim=8):
        self.bins = bins_per_dim
        self.low = np.array([-2.4, -3.0, -0.20, -3.5], dtype=np.float32)
        self.high = np.array([2.4, 3.0, 0.20, 3.5], dtype=np.float32)
        self.edges = [np.linspace(self.low[i], self.high[i], bins_per_dim + 1)
                      for i in range(4)]
        self._n_states = bins_per_dim ** 4

    def __call__(self, obs):
        idx = 0
        for i in range(4):
            clipped = np.clip(obs[i], self.low[i], self.high[i])
            if self.bins == 1:
                bin_i = 0
            else:
                bin_i = int(np.digitize(clipped, self.edges[i][1:-1]))
            idx = idx * self.bins + bin_i
        return idx

    @property
    def n_states(self):
        return self._n_states


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_behavioral(n_episodes, horizon, seed):
    env = CartPoleWindPCH(task=Task(learning_regime="see"))
    returns = []
    for ep in range(n_episodes):
        env.reset(seed=seed + ep)
        ep_r = 0.0
        for _ in range(horizon):
            _, r, term, trunc, _ = env.see()
            ep_r += r
            if term or trunc:
                break
        returns.append(ep_r)
    env.close()
    return returns


def train_ucbq(n_episodes, horizon, seed, disc):
    env = CartPoleWindPCH(task=Task(learning_regime="do"))
    agent = UCBQ(n_states=disc.n_states, n_actions=2, delta=DELTA)
    returns = []
    start = time.time()
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_r = 0.0
        for _ in range(horizon):
            a = agent.act(s)
            obs_next, r, term, trunc, info = env.do(lambda o, act=a: act)
            s_next = disc(obs_next)
            agent.update(s, a, r, s_next)
            ep_r += r
            s = s_next
            if term or trunc:
                break
        returns.append(ep_r)
        if (ep + 1) % max(1, n_episodes // 10) == 0:
            print(f"  UCBQ  ep {ep+1:4d}/{n_episodes} | return={ep_r:6.1f} | "
                  f"avg100={np.mean(returns[-100:]):6.1f}")
    env.close()
    return {"returns": returns, "agent": agent, "time": time.time() - start}


def train_ucbvi(n_episodes, horizon, seed, disc):
    env = CartPoleWindPCH(task=Task(learning_regime="ctf_do"))
    agent = UCBVI(
        num_states=disc.n_states, n_actions=2,
        horizon=horizon, delta=DELTA, epsilon=EPSILON, seed=seed,
    )
    returns = []
    start = time.time()
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_r = 0.0
        agent.plan()
        for _ in range(horizon):
            x_int = np.argmax(agent.V[s, :])
            a = agent.act(s, x_int)
            obs_next, r, term, trunc, info = env.do(lambda o, act=a: act)
            s_next = disc(obs_next)
            # Wind may modify the action — use realized action
            realized = info.get("realised_action", a) if "realised_action" in info else a
            agent.update(s, x_int, realized, r, s_next)
            ep_r += r
            s = s_next
            if term or trunc:
                break
        returns.append(ep_r)
        if (ep + 1) % max(1, n_episodes // 10) == 0:
            print(f"  UCBVI ep {ep+1:4d}/{n_episodes} | return={ep_r:6.1f} | "
                  f"avg100={np.mean(returns[-100:]):6.1f}")
    env.close()
    return {"returns": returns, "agent": agent, "time": time.time() - start}


def evaluate(agent, disc, mode="ucbq", n_eps=100, horizon=200, seed=999):
    env = CartPoleWindPCH(task=Task(learning_regime="do"))
    returns = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        ep_r = 0.0
        if mode == "ucbvi":
            agent.plan()
        for _ in range(horizon):
            if mode == "ucbvi":
                x_int = np.argmax(agent.V[s, :])
                a = int(np.argmax(agent.Q[s, x_int]))
            else:
                a = int(np.argmax(agent.Q[s]))
            obs, r, term, trunc, _ = env.do(lambda o, act=a: act)
            ep_r += r
            s = disc(obs)
            if term or trunc:
                break
        returns.append(ep_r)
    env.close()
    return returns


def evaluate_behavioral(n_eps=100, horizon=200, seed=999):
    env = CartPoleWindPCH(task=Task(learning_regime="see"))
    returns = []
    for ep in range(n_eps):
        env.reset(seed=seed + ep)
        ep_r = 0.0
        for _ in range(horizon):
            _, r, term, trunc, _ = env.see()
            ep_r += r
            if term or trunc:
                break
        returns.append(ep_r)
    env.close()
    return returns


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Approach 3: CartPoleWind Causal Hierarchy Comparison")
    disc = CartPoleDiscretiser(bins_per_dim=8)
    print(f"States: {disc.n_states} (8^4), Actions: 2, Episodes: {EPISODES}")

    # Baseline
    print("\n--- Behavioral Baseline (see) ---")
    t0 = time.time()
    baseline = train_behavioral(EPISODES, HORIZON, SEED)
    print(f"Done in {time.time()-t0:.1f}s | Mean: {np.mean(baseline):.1f}")

    # UCBQ
    print("\n--- UCBQ (do) ---")
    ucbq = train_ucbq(EPISODES, HORIZON, SEED, disc)
    print(f"Done in {ucbq['time']:.1f}s | Mean: {np.mean(ucbq['returns']):.1f}")

    # UCBVI
    print("\n--- UCBVI (ctf_do) ---")
    ucbvi = train_ucbvi(EPISODES, HORIZON, SEED, disc)
    print(f"Done in {ucbvi['time']:.1f}s | Mean: {np.mean(ucbvi['returns']):.1f}")

    # Eval
    print("\n--- Evaluation ---")
    eval_base = evaluate_behavioral()
    eval_ucbq = evaluate(ucbq["agent"], disc, "ucbq")
    eval_ucbvi = evaluate(ucbvi["agent"], disc, "ucbvi")

    for name, ev in [("Behavioral (see)", eval_base), ("UCBQ (do)", eval_ucbq),
                      ("UCBVI (ctf_do)", eval_ucbvi)]:
        print(f"  {name:25s}: {np.mean(ev):8.1f} +/- {np.std(ev):6.1f}")

    # Improvement
    base_mean = np.mean(eval_base)
    print(f"\nUCBQ improvement over baseline: {(np.mean(eval_ucbq)-base_mean)/abs(base_mean)*100:+.1f}%")
    print(f"UCBVI improvement over baseline: {(np.mean(eval_ucbvi)-base_mean)/abs(base_mean)*100:+.1f}%")

    # Plot
    def ma(d, w=50):
        if len(d) < w: return np.array([np.mean(d)] * len(d))
        return np.convolve(d, np.ones(w) / w, mode="valid")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    ax.plot(baseline, alpha=0.2, color="gray")
    ax.plot(ucbq["returns"], alpha=0.2, color="steelblue")
    ax.plot(ucbvi["returns"], alpha=0.2, color="darkorange")
    ax.plot(ma(np.array(baseline), 50), color="gray", linewidth=2, label="Behavioral (see)")
    ax.plot(ma(np.array(ucbq["returns"]), 50), color="steelblue", linewidth=2, label="UCBQ (do)")
    ax.plot(ma(np.array(ucbvi["returns"]), 50), color="darkorange", linewidth=2, label="UCBVI (ctf_do)")
    ax.set_xlabel("Episode"); ax.set_ylabel("Return")
    ax.set_title("CartPoleWind Training"); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1]
    datasets = [eval_base, eval_ucbq, eval_ucbvi]
    labels = ["Behavioral\n(see) L1", "UCBQ\n(do) L2", "UCBVI\n(ctf_do) L3"]
    colors = ["gray", "steelblue", "darkorange"]
    bp = ax.boxplot(datasets, tick_labels=labels, patch_artist=True, widths=0.4)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color); patch.set_alpha(0.6)
    for i, (data, color) in enumerate(zip(datasets, colors)):
        jitter = np.random.normal(0, 0.04, size=len(data))
        ax.scatter(np.ones(len(data)) * (i + 1) + jitter, data, alpha=0.2, color=color, s=6)
    ax.set_ylabel("Return"); ax.set_title("Evaluation: Pearl Causal Hierarchy")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[2]
    x = np.arange(3)
    means = [np.mean(d) for d in datasets]
    stds = [np.std(d) for d in datasets]
    bars = ax.bar(x, means, color=colors, alpha=0.7, edgecolor="white")
    ax.errorbar(x, means, yerr=stds, fmt="none", color="black", capsize=8, linewidth=2)
    ax.set_xticks(x); ax.set_xticklabels(["L1: see", "L2: do", "L3: ctf_do"])
    ax.set_ylabel("Mean Return"); ax.set_title("Causal Level → Performance")
    ax.grid(alpha=0.3, axis="y")
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{mean:.1f}", ha="center", fontweight="bold")

    plt.tight_layout()
    figpath = os.path.join(OUTPUT_DIR, "approach3_cartpole.png")
    plt.savefig(figpath, bbox_inches="tight")
    print(f"\nSaved: {figpath}")

    with open(os.path.join(OUTPUT_DIR, "approach3_cartpole.json"), "w") as f:
        json.dump({
            "behavioral_eval_mean": float(np.mean(eval_base)),
            "behavioral_eval_std": float(np.std(eval_base)),
            "ucbq_eval_mean": float(np.mean(eval_ucbq)),
            "ucbq_eval_std": float(np.std(eval_ucbq)),
            "ucbvi_eval_mean": float(np.mean(eval_ucbvi)),
            "ucbvi_eval_std": float(np.std(eval_ucbvi)),
            "ucbq_improvement_pct": float((np.mean(eval_ucbq) - base_mean) / abs(base_mean) * 100),
            "ucbvi_improvement_pct": float((np.mean(eval_ucbvi) - base_mean) / abs(base_mean) * 100),
        }, f, indent=2)

    print("Done!")
