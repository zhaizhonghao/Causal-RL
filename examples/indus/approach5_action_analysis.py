"""
Action distribution analysis: compare what actions learned policies take
vs the biased baseline. Shows how L2/L3 correct the "stuck throttle" error.
"""

import os, sys, json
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

BINS_PER_DIM = 2
EPISODES = 1000
HORIZON = 30
DELTA = 0.1
EPSILON = 0.05
SEED = 42
PLAN_SWEEPS = 3

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

disc = IBDiscretiser(bins_per_dim=BINS_PER_DIM)
act_disc = ActionDiscretiser(coarse=False)     # 27 actions
act_disc_c = ActionDiscretiser(coarse=True)     # 8 actions
BROKEN = act_disc(26)  # [1, 1, 1]


def biased_policy(obs, sp=None):
    return BROKEN.copy()


def make_env(noise_std):
    return IndustrialBenchmarkPCH(
        task=Task(learning_regime="do"),
        actuator_noise_std=noise_std, reward_scale=500.0,
    )


def train_and_collect_actions(noise_std):
    """Train UCBQ and UCBVI, collect action distributions during eval."""
    # ---- UCBQ L2 ----
    env = make_env(noise_std)
    agent_l2 = UCBQ(n_states=disc.n_states, n_actions=act_disc.n_actions, delta=DELTA)
    for ep in range(EPISODES):
        obs, _ = env.reset(seed=SEED + ep)
        s = disc(obs)
        for _ in range(HORIZON):
            a_idx = agent_l2.act(s)
            obs_next, r, term, trunc, info = env.do(lambda o, a=act_disc(a_idx): a)
            s_next = disc(obs_next)
            agent_l2.update(s, act_disc.to_idx(info.get("executed_action", act_disc(a_idx))), r, s_next)
            s = s_next
            if term or trunc: break
    env.close()

    # ---- UCBVI L3 ----
    env = make_env(noise_std)
    agent_l3 = UCBVI(
        num_states=disc.n_states, n_actions=act_disc_c.n_actions,
        horizon=HORIZON, delta=DELTA, epsilon=EPSILON, seed=SEED,
    )
    for ep in range(EPISODES):
        obs, _ = env.reset(seed=SEED + ep)
        s = disc(obs)
        agent_l3.plan(num_sweeps=PLAN_SWEEPS)
        for _ in range(HORIZON):
            x_int = np.argmax(agent_l3.V[s, :])
            a_idx = agent_l3.act(s, x_int)
            obs_next, r, term, trunc, info = env.do(lambda o, a=act_disc_c(a_idx): a)
            s_next = disc(obs_next)
            agent_l3.update(s, x_int, act_disc_c.to_idx(info.get("executed_action", act_disc_c(a_idx))), r, s_next)
            s = s_next
            if term or trunc: break
    env.close()

    # ---- Collect actions from greedy evaluation ----
    l1_actions = []  # biased: always [1,1,1]
    l2_actions = []
    l3_actions = []

    env = make_env(noise_std)
    for ep in range(200):
        obs, _ = env.reset(seed=999 + ep)
        s = disc(obs)
        for _ in range(HORIZON):
            # L1: always broken action
            l1_actions.append(26)

            # L2 greedy
            l2_actions.append(int(np.argmax(agent_l2.Q[s])))

            # L3 greedy
            x_int = np.argmax(agent_l3.V[s, :])
            l3_actions.append(int(np.argmax(agent_l3.Q[s, x_int])))

            _, r, term, trunc, _ = env.do(lambda o, a=act_disc(int(np.argmax(agent_l2.Q[s]))): a)
            s = disc(obs)
            if term or trunc:
                break
    env.close()

    return {"l1": l1_actions, "l2": l2_actions, "l3": l3_actions}


def make_env_see(noise_std):
    return IndustrialBenchmarkPCH(
        task=Task(learning_regime="see"),
        actuator_noise_std=noise_std, reward_scale=500.0,
        policy=biased_policy,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    all_actions = {}
    for noise_std in [0.0, 0.15]:
        print(f"Training & collecting actions at noise={noise_std}...", flush=True)
        all_actions[noise_std] = train_and_collect_actions(noise_std)
        print(f"  L1 (biased): {len(set(all_actions[noise_std]['l1']))} unique actions "
              f"(expected 1: action 26)")
        print(f"  L2 (UCBQ):   {len(set(all_actions[noise_std]['l2']))} unique actions")
        print(f"  L3 (UCBVI):  {len(set(all_actions[noise_std]['l3']))} unique actions")

    # ---- Plot ----
    fig, axes = plt.subplots(2, 3, figsize=(22, 12))

    for row, (noise_std, label) in enumerate([(0.0, "Clean"), (0.15, "Noisy")]):
        actions = all_actions[noise_std]

        # L1 histogram (always action 26)
        ax = axes[row, 0]
        ax.hist(actions["l1"], bins=np.arange(28)-0.5, color="crimson", alpha=0.7, edgecolor="white")
        ax.set_xlabel("Action Index"); ax.set_ylabel("Count")
        ax.set_title(f"L1: Biased Policy [{label}] — 100% Action 26 [1,1,1]")
        ax.set_xticks([0, 13, 26])
        ax.set_xticklabels(["0\n[-1,-1,-1]", "13\n[0,0,0]", "26\n[1,1,1]"])
        ax.grid(alpha=0.3, axis="y")

        # L2 histogram
        ax = axes[row, 1]
        counts = np.bincount(actions["l2"], minlength=27)
        colors = ["crimson" if i == 26 else "steelblue" if counts[i] > 0 else "lightgray"
                  for i in range(27)]
        ax.bar(range(27), counts, color=colors, alpha=0.7, edgecolor="white")
        ax.set_xlabel("Action Index"); ax.set_ylabel("Count")
        top_actions = np.argsort(counts)[-5:]
        ax.set_title(f"L2: UCBQ (do) [{label}] — learned to avoid action 26\n"
                     f"Top actions: {list(top_actions)}")
        ax.set_xticks([0, 13, 26])
        ax.set_xticklabels(["0\n[-1,-1,-1]", "13\n[0,0,0]", "26\n[1,1,1]"])
        ax.grid(alpha=0.3, axis="y")

        # L3 histogram
        ax = axes[row, 2]
        # Map L3 actions (8 coarse) to meaningful display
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
    figpath = os.path.join(OUTPUT_DIR, "approach5_action_distribution.png")
    plt.savefig(figpath, bbox_inches="tight")
    print(f"\nSaved: {figpath}")

    # ---- Summary stats ----
    for noise_std, label in [(0.0, "Clean"), (0.15, "Noisy")]:
        a = all_actions[noise_std]
        l2_counts = np.bincount(a["l2"], minlength=27)
        l3_counts = np.bincount(a["l3"], minlength=8)
        print(f"\n[{label}] Action distribution:")
        print(f"  L1: 100% action 26 [1,1,1]")
        print(f"  L2: {np.count_nonzero(l2_counts)}/27 actions used, "
              f"action 26 used {l2_counts[26]} times ({l2_counts[26]/len(a['l2'])*100:.1f}%)")
        print(f"       Top-5 actions: {np.argsort(l2_counts)[-5:][::-1]}")
        print(f"  L3: {np.count_nonzero(l3_counts)}/8 actions used")
        print(f"       Action distribution: {l3_counts}")

    print("\nDone!")
