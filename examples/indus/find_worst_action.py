"""Quick scan: evaluate each of the 27 discrete actions to find the worst one."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
from indus_scm import IndustrialBenchmarkPCH, ActionDiscretiser
from causal_gym.core import Task

act_disc = ActionDiscretiser(coarse=False)
results = {}

for idx in range(act_disc.n_actions):
    action = act_disc(idx)
    env = IndustrialBenchmarkPCH(
        task=Task(learning_regime="do"),
        actuator_noise_std=0.0, reward_scale=500.0,
    )
    returns = []
    for ep in range(50):
        env.reset(seed=42 + ep)
        ep_r = 0.0
        for _ in range(50):
            _, r, term, trunc, _ = env.do(lambda o, a=action: a)
            ep_r += r
            if term or trunc:
                break
        returns.append(ep_r)
    env.close()
    results[idx] = (np.mean(returns), np.std(returns))
    print(f"  Action {idx:2d} {action}: mean={results[idx][0]:7.2f} +/- {results[idx][1]:6.2f}")

# Best and worst
sorted_results = sorted(results.items(), key=lambda x: x[1][0])
print(f"\nWorst: Action {sorted_results[0][0]} {act_disc(sorted_results[0][0])} = {sorted_results[0][1][0]:.2f}")
print(f"Best:  Action {sorted_results[-1][0]} {act_disc(sorted_results[-1][0])} = {sorted_results[-1][1][0]:.2f}")
