"""
Approach 1: Improved DQN with state normalization, Double DQN, soft target updates.
"""

import os, sys, time, json, random

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from collections import deque

from indus_scm import IndustrialBenchmarkPCH, ActionDiscretiser
from causal_gym.core import Task

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
EPISODES = 2000
HORIZON = 50
SEED = 42
DEVICE = "cpu"

act_disc = ActionDiscretiser(coarse=False)  # 27 actions
N_ACTIONS = act_disc.n_actions
STATE_DIM = 6

# Known observation ranges from IndustrialBenchmarkSCM
OBS_LOW  = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
OBS_HIGH = np.array([100.0, 100.0, 100.0, 100.0, 1000.0, 1000.0], dtype=np.float32)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# State normalizer
# ---------------------------------------------------------------------------
class StateNormalizer:
    """Normalize state to [0, 1] using known observation bounds."""
    def __init__(self, low, high):
        self.low = torch.FloatTensor(low).to(DEVICE)
        self.range = torch.FloatTensor(high - low).to(DEVICE)
        self.range[self.range < 1e-6] = 1.0

    def __call__(self, state):
        s = torch.as_tensor(state, dtype=torch.float32, device=DEVICE)
        return (s - self.low) / self.range


# ---------------------------------------------------------------------------
# Q-Network with LayerNorm for stability
# ---------------------------------------------------------------------------
class QNetwork(nn.Module):
    def __init__(self, state_dim, n_actions, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, n_actions),
        )

    def forward(self, state):
        return self.net(state)


# ---------------------------------------------------------------------------
# Double DQN Agent with soft target updates
# ---------------------------------------------------------------------------
class DoubleDQNAgent:
    def __init__(self, state_dim, n_actions, lr=3e-4, gamma=0.99,
                 epsilon=1.0, eps_min=0.02, eps_decay=0.997,
                 buffer_size=200000, batch_size=128, tau=0.005):
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.eps_min = eps_min
        self.eps_decay = eps_decay
        self.batch_size = batch_size
        self.tau = tau

        self.q_net = QNetwork(state_dim, n_actions).to(DEVICE)
        self.target_net = QNetwork(state_dim, n_actions).to(DEVICE)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.replay = deque(maxlen=buffer_size)
        self.normalizer = StateNormalizer(OBS_LOW, OBS_HIGH)

    def act(self, state, evaluate=False):
        if not evaluate and random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        s = self.normalizer(state).unsqueeze(0)
        with torch.no_grad():
            q_vals = self.q_net(s)
        return int(q_vals.argmax().item())

    def store(self, s, a, r, s_next, done):
        self.replay.append((s, a, r, s_next, done))

    def update(self):
        if len(self.replay) < self.batch_size:
            return
        batch = random.sample(self.replay, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.stack([self.normalizer(s) for s in states])
        next_states = torch.stack([self.normalizer(s) for s in next_states])
        actions = torch.LongTensor(actions).unsqueeze(1).to(DEVICE)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(DEVICE)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(DEVICE)

        # Double DQN: online net selects action, target net evaluates it
        q_vals = self.q_net(states).gather(1, actions)
        with torch.no_grad():
            next_actions = self.q_net(next_states).argmax(1, keepdim=True)
            next_q = self.target_net(next_states).gather(1, next_actions)
            target = rewards + self.gamma * next_q * (1 - dones)

        loss = nn.SmoothL1Loss()(q_vals, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()

        # Soft target update
        with torch.no_grad():
            for tp, op in zip(self.target_net.parameters(), self.q_net.parameters()):
                tp.copy_(self.tau * op + (1 - self.tau) * tp)

        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)


# ---------------------------------------------------------------------------
# Baseline: discrete random policy for comparison
# ---------------------------------------------------------------------------
def evaluate_baseline(n_eps=100, horizon=50, seed=999, noise_std=0.0):
    env = IndustrialBenchmarkPCH(
        task=Task(learning_regime="do"),
        actuator_noise_std=noise_std, reward_scale=500.0,
    )
    returns = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=seed + ep)
        ep_return = 0.0
        for _ in range(horizon):
            a_idx = random.randrange(N_ACTIONS)
            obs, r, term, trunc, _ = env.do(lambda o, a=act_disc(a_idx): a)
            ep_return += r
            if term or trunc:
                break
        returns.append(ep_return)
    env.close()
    return returns


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_dqn(noise_std, n_episodes, horizon, seed):
    env = IndustrialBenchmarkPCH(
        task=Task(learning_regime="do"),
        actuator_noise_std=noise_std, reward_scale=500.0,
    )
    agent = DoubleDQNAgent(STATE_DIM, N_ACTIONS)
    returns = []
    start = time.time()
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_return = 0.0
        for step in range(horizon):
            a_idx = agent.act(obs)
            intended = act_disc(a_idx)
            obs_next, r, term, trunc, info = env.do(lambda o, a=intended: a)
            ep_return += r
            agent.store(obs, a_idx, r, obs_next, term or trunc)
            agent.update()
            obs = obs_next
            if term or trunc:
                break
        returns.append(ep_return)
        if (ep + 1) % max(1, n_episodes // 10) == 0:
            chunk = returns[-200:] if len(returns) >= 200 else returns
            print(f"  DQN ep {ep+1:4d}/{n_episodes} | return={ep_return:7.2f} | "
                  f"avg={np.mean(chunk):7.2f} | eps={agent.epsilon:.3f}")
    env.close()
    return {"returns": returns, "agent": agent, "time": time.time() - start}


def evaluate_dqn(agent, noise_std, n_eps=200, horizon=50, seed=999):
    env = IndustrialBenchmarkPCH(
        task=Task(learning_regime="do"),
        actuator_noise_std=noise_std, reward_scale=500.0,
    )
    returns = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=seed + ep)
        ep_return = 0.0
        for _ in range(horizon):
            a_idx = agent.act(obs, evaluate=True)
            obs, r, term, trunc, _ = env.do(lambda o, a=act_disc(a_idx): a)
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
    print("=" * 60)
    print("Approach 1: Improved Double DQN on Industrial Benchmark")
    print(f"States: continuous (6D) normalized to [0,1]")
    print(f"Actions: {N_ACTIONS}, Episodes: {EPISODES}, Horizon: {HORIZON}")
    print(f"Double DQN, LayerNorm, Soft target updates, SmoothL1 loss")
    print("=" * 60)

    all_results = {}

    for noise_label, noise_std in [("clean", 0.0), ("noisy", 0.15)]:
        print(f"\n{'='*40}")
        print(f"=== {noise_label.upper()} (actuator_noise_std={noise_std}) ===")

        # Baseline
        print("--- Discrete Random Baseline ---")
        baseline_eval = evaluate_baseline(noise_std=noise_std)
        print(f"Baseline eval: mean={np.mean(baseline_eval):.2f} +/- {np.std(baseline_eval):.2f}")

        # Train
        print(f"--- Training Double DQN ---")
        res = train_dqn(noise_std, EPISODES, HORIZON, SEED)
        print(f"Training done in {res['time']:.1f}s")

        # Eval
        eval_returns = evaluate_dqn(res["agent"], noise_std)
        eval_mean, eval_std = np.mean(eval_returns), np.std(eval_returns)
        print(f"Eval: mean={eval_mean:.2f} +/- {eval_std:.2f}")

        improvement = (eval_mean - np.mean(baseline_eval)) / abs(np.mean(baseline_eval)) * 100
        print(f"Improvement over baseline: {improvement:+.1f}%")

        all_results[noise_label] = {
            "train_returns": res["returns"],
            "eval_returns": eval_returns,
            "baseline_eval": baseline_eval,
            "time": res["time"],
        }

    # -------------------------------------------------------------------
    # Plot
    # -------------------------------------------------------------------
    def ma(data, window=100):
        if len(data) < window:
            return np.array([np.mean(data)] * len(data))
        return np.convolve(data, np.ones(window) / window, mode="valid")

    fig, axes = plt.subplots(2, 3, figsize=(20, 10))

    for row, (noise_label, noise_std) in enumerate([("clean", 0.0), ("noisy", 0.15)]):
        res = all_results[noise_label]
        suffix = f" [{noise_label}]"

        # Training curve
        ax = axes[row, 0]
        ax.plot(res["train_returns"], alpha=0.15, color="steelblue")
        ax.plot(ma(np.array(res["train_returns"])), color="steelblue", linewidth=2)
        ax.axhline(y=np.mean(res["baseline_eval"]), color="gray", linestyle="--", linewidth=2, label="Baseline mean")
        ax.set_xlabel("Episode"); ax.set_ylabel("Return")
        ax.set_title(f"Double DQN Training{suffix}"); ax.legend(); ax.grid(alpha=0.3)

        # Evaluation distribution
        ax = axes[row, 1]
        bins = np.linspace(min(res["eval_returns"]), max(res["eval_returns"]), 25)
        ax.hist(res["eval_returns"], bins=bins, color="steelblue", alpha=0.7, edgecolor="white", label="DQN")
        ax.hist(res["baseline_eval"], bins=bins, color="gray", alpha=0.4, edgecolor="white", label="Baseline")
        ax.axvline(np.mean(res["eval_returns"]), color="steelblue", linestyle="--", linewidth=2)
        ax.axvline(np.mean(res["baseline_eval"]), color="gray", linestyle="--", linewidth=2)
        ax.set_xlabel("Return"); ax.set_ylabel("Frequency")
        ax.set_title(f"Evaluation Distribution{suffix}"); ax.legend(); ax.grid(alpha=0.3)

        # Boxplot comparison
        ax = axes[row, 2]
        datasets = [res["baseline_eval"], res["eval_returns"]]
        bp = ax.boxplot(datasets, tick_labels=["Baseline\n(random)", "Double DQN"],
                         patch_artist=True, widths=0.4)
        for patch, color in zip(bp["boxes"], ["gray", "steelblue"]):
            patch.set_facecolor(color); patch.set_alpha(0.6)
        ax.set_ylabel("Return"); ax.set_title(f"Baseline vs DQN{suffix}"); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    figpath = os.path.join(OUTPUT_DIR, "approach1_dqn_results.png")
    plt.savefig(figpath, bbox_inches="tight")
    print(f"\nSaved: {figpath}")

    # Summary
    print(f"\n{'='*70}")
    print(f"{'Setting':8s} | {'Method':20s} | {'Eval Mean':>10s} | {'Eval Std':>10s} | {'vs Baseline':>12s}")
    print(f"{'='*70}")
    for nl in ["clean", "noisy"]:
        r = all_results[nl]
        base_mean = np.mean(r["baseline_eval"])
        eval_mean = np.mean(r["eval_returns"])
        imp = (eval_mean - base_mean) / abs(base_mean) * 100
        print(f"{nl:8s} | {'Baseline (random)':20s} | {base_mean:8.2f} | {np.std(r['baseline_eval']):8.2f} | {'--':>12s}")
        print(f"{nl:8s} | {'Double DQN':20s} | {eval_mean:8.2f} | {np.std(r['eval_returns']):8.2f} | {imp:+8.1f}%")

    with open(os.path.join(OUTPUT_DIR, "approach1_dqn.json"), "w") as f:
        json.dump({
            "clean_baseline_eval_mean": float(np.mean(all_results["clean"]["baseline_eval"])),
            "clean_baseline_eval_std": float(np.std(all_results["clean"]["baseline_eval"])),
            "clean_dqn_eval_mean": float(np.mean(all_results["clean"]["eval_returns"])),
            "clean_dqn_eval_std": float(np.std(all_results["clean"]["eval_returns"])),
            "noisy_baseline_eval_mean": float(np.mean(all_results["noisy"]["baseline_eval"])),
            "noisy_baseline_eval_std": float(np.std(all_results["noisy"]["baseline_eval"])),
            "noisy_dqn_eval_mean": float(np.mean(all_results["noisy"]["eval_returns"])),
            "noisy_dqn_eval_std": float(np.std(all_results["noisy"]["eval_returns"])),
        }, f, indent=2)

    print("Done!")
