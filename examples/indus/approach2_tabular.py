"""
Approach 2: Optimized tabular UCB with fine discretization.
Uses 4 bins per dim (4096 states), reward normalization, and more episodes.
"""
import os, sys, time, json

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from indus_scm import IndustrialBenchmarkPCH, IBDiscretiser, ActionDiscretiser
from causal_gym.core import Task
from causal_rl.algo.ctf_do.ucbq import UCBQ
from causal_rl.algo.ctf_do.ucbvi import UCBVI

BINS = 4            # 4^6 = 4096 states
EPISODES = 2000
HORIZON = 50
DELTA = 0.1
EPSILON = 0.05
SEED = 42
PLAN_SWEEPS = 3

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

disc = IBDiscretiser(bins_per_dim=BINS)
act_disc = ActionDiscretiser(coarse=False)   # 27 actions
act_disc_c = ActionDiscretiser(coarse=True)   # 8 actions

print(f"Approach 2: states={disc.n_states}, UCBQ_actions={act_disc.n_actions}, "
      f"UCBVI_actions={act_disc_c.n_actions}, episodes={EPISODES}")


def train_ucbq(n_episodes, horizon, noise_std, seed):
    env = IndustrialBenchmarkPCH(
        task=Task(learning_regime="do"),
        actuator_noise_std=noise_std, reward_scale=500.0,
    )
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
        if (ep + 1) % max(1, n_episodes // 10) == 0:
            avg100 = np.mean(returns[-100:]) if len(returns) >= 100 else np.mean(returns)
            print(f"  UCBQ  ep {ep+1:4d}/{n_episodes} | return={ep_return:7.2f} | "
                  f"avg100={avg100:7.2f}")
    env.close()
    return {"returns": returns, "agent": agent, "time": time.time() - start}


def train_ucbvi(n_episodes, horizon, noise_std, seed):
    env = IndustrialBenchmarkPCH(
        task=Task(learning_regime="do"),
        actuator_noise_std=noise_std, reward_scale=500.0,
    )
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
            x_int = np.argmax(agent.V[s, :])
            a_idx = agent.act(s, x_int)
            intended = act_disc_c(a_idx)
            obs_next, r, term, trunc, info = env.do(lambda o, a=intended: a)
            s_next = disc(obs_next)
            actual = info.get("executed_action", intended)
            actual_idx = act_disc_c.to_idx(actual)
            agent.update(s, x_int, actual_idx, r, s_next)
            ep_return += r
            s = s_next
            if term or trunc:
                break
        returns.append(ep_return)
        if (ep + 1) % max(1, n_episodes // 10) == 0:
            avg100 = np.mean(returns[-100:]) if len(returns) >= 100 else np.mean(returns)
            print(f"  UCBVI ep {ep+1:4d}/{n_episodes} | return={ep_return:7.2f} | "
                  f"avg100={avg100:7.2f}")
    env.close()
    return {"returns": returns, "agent": agent, "time": time.time() - start}


def evaluate(agent, act_d, noise_std, mode="ucbq", n_eps=100, horizon=50, seed=999):
    env = IndustrialBenchmarkPCH(
        task=Task(learning_regime="do"),
        actuator_noise_std=noise_std, reward_scale=500.0,
    )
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
if __name__ == "__main__":
    all_results = {}
    for noise_label, noise_std in [("clean", 0.0), ("noisy", 0.15)]:
        print(f"\n{'='*60}")
        print(f"=== {noise_label.upper()} (noise_std={noise_std}) ===")

        print("--- UCBQ ---")
        ucbq = train_ucbq(EPISODES, HORIZON, noise_std, SEED)
        eval_ucbq = evaluate(ucbq["agent"], act_disc, noise_std, "ucbq")
        print(f"UCBQ eval: {np.mean(eval_ucbq):.2f} +/- {np.std(eval_ucbq):.2f}")

        print("--- UCBVI ---")
        ucbvi = train_ucbvi(EPISODES, HORIZON, noise_std, SEED)
        eval_ucbvi = evaluate(ucbvi["agent"], act_disc_c, noise_std, "ucbvi")
        print(f"UCBVI eval: {np.mean(eval_ucbvi):.2f} +/- {np.std(eval_ucbvi):.2f}")

        all_results[noise_label] = {
            "ucbq_train": ucbq["returns"], "ucbq_eval": eval_ucbq,
            "ucbvi_train": ucbvi["returns"], "ucbvi_eval": eval_ucbvi,
        }

    # Plot
    def ma(data, w=50):
        if len(data) < w: return np.array([np.mean(data)] * len(data))
        return np.convolve(data, np.ones(w) / w, mode="valid")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for row, nl in enumerate(["clean", "noisy"]):
        r = all_results[nl]
        ax = axes[row, 0]
        ax.plot(ma(np.array(r["ucbq_train"]), 30), color="steelblue", linewidth=2, label="UCBQ")
        ax.plot(ma(np.array(r["ucbvi_train"]), 30), color="darkorange", linewidth=2, label="UCBVI")
        ax.set_xlabel("Episode"); ax.set_ylabel("Return (30-ep MA)")
        ax.set_title(f"Training [{nl}]"); ax.legend(); ax.grid(alpha=0.3)

        ax = axes[row, 1]
        datasets = [r["ucbq_eval"], r["ucbvi_eval"]]
        bp = ax.boxplot(datasets, tick_labels=["UCBQ", "UCBVI"], patch_artist=True, widths=0.4)
        for patch, color in zip(bp["boxes"], ["steelblue", "darkorange"]):
            patch.set_facecolor(color); patch.set_alpha(0.6)
        ax.set_ylabel("Return"); ax.set_title(f"Evaluation [{nl}]"); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    figpath = os.path.join(OUTPUT_DIR, "approach2_tabular.png")
    plt.savefig(figpath, bbox_inches="tight")
    print(f"\nSaved: {figpath}")

    # Summary
    print(f"\n{'='*70}")
    print(f"{'Setting':8s} | {'Method':10s} | {'Eval Mean':>12s} | {'Eval Std':>10s}")
    print(f"{'='*70}")
    for nl in ["clean", "noisy"]:
        for method, key in [("UCBQ", "ucbq_eval"), ("UCBVI", "ucbvi_eval")]:
            ev = all_results[nl][key]
            print(f"{nl:8s} | {method:10s} | {np.mean(ev):10.2f} | {np.std(ev):8.2f}")

    with open(os.path.join(OUTPUT_DIR, "approach2_tabular.json"), "w") as f:
        json.dump({
            "clean_ucbq_eval_mean": float(np.mean(all_results["clean"]["ucbq_eval"])),
            "clean_ucbq_eval_std": float(np.std(all_results["clean"]["ucbq_eval"])),
            "clean_ucbvi_eval_mean": float(np.mean(all_results["clean"]["ucbvi_eval"])),
            "clean_ucbvi_eval_std": float(np.std(all_results["clean"]["ucbvi_eval"])),
            "noisy_ucbq_eval_mean": float(np.mean(all_results["noisy"]["ucbq_eval"])),
            "noisy_ucbq_eval_std": float(np.std(all_results["noisy"]["ucbq_eval"])),
            "noisy_ucbvi_eval_mean": float(np.mean(all_results["noisy"]["ucbvi_eval"])),
            "noisy_ucbvi_eval_std": float(np.std(all_results["noisy"]["ucbvi_eval"])),
        }, f, indent=2)

    print("Done!")
