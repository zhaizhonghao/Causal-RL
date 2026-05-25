"""
Industrial Benchmark SCM/PCH wrappers for causal RL.
Treats the operational setpoint as the primary exogenous variable,
analogous to "wind" in CartPoleWind.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from industrial_benchmark_python.IDS import IDS

from causal_gym.core import SCM, PCH, Task, Graph
from causal_gym.core.types import ObsType, ActType, PolicyType


class IndustrialBenchmarkSCM(SCM):
    """SCM wrapping the Siemens Industrial Benchmark.

    The exogenous variable is the *operational setpoint* (p), which
    governs the dynamics and stochasticity of the entire system.
    Hidden state (fatigue hidden vars, goldstone miscalibration)
    creates unobserved confounding between actions and outcomes.

    Actuator noise (actuator_noise_std) creates a realistic gap between
    *intended* and *executed* actions, enabling counterfactual reasoning.
    """

    def __init__(
        self,
        *,
        max_episode_steps: int = 100,
        setpoint_mean: float = 50.0,
        setpoint_std: float = 5.0,
        actuator_noise_std: float = 0.1,
        reward_scale: float = 500.0,
        init_seed: int | None = None,
        policy: PolicyType | None = None,
    ) -> None:
        super().__init__()
        self.max_episode_steps = max_episode_steps
        self._elapsed_steps = 0

        self.setpoint_mean = setpoint_mean
        self.setpoint_std = setpoint_std
        self.actuator_noise_std = actuator_noise_std
        self.reward_scale = reward_scale
        self.current_setpoint: float | None = None

        self._init_seed = init_seed
        self._ids: IDS | None = None

        # Store last intended/actual action for diagnostics
        self._last_intended: np.ndarray | None = None
        self._last_actual: np.ndarray | None = None

        # Continuous action/observation spaces (3 actions, 6 obs)
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        )
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([100.0, 100.0, 100.0, 100.0, 1000.0, 1000.0], dtype=np.float32),
        )

        if policy is not None:
            self.policy = policy
        else:
            self.policy = lambda obs, sp: self.action_space.sample()

    # ------------------------------------------------------------------
    #  Causal-Gym API
    # ------------------------------------------------------------------
    def sample_u(self):
        self.current_setpoint = float(
            np.clip(
                self.np_random.normal(self.setpoint_mean, self.setpoint_std),
                0.0,
                100.0,
            )
        )
        return {"u_setpoint": self.current_setpoint}

    # ------------------------------------------------------------------
    #  Gym-style interface
    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self._elapsed_steps = 0

        exo = self.sample_u()
        sp = int(round(self.current_setpoint))

        if self._init_seed is not None:
            self._init_seed = self.np_random.integers(0, 100000)

        self._ids = IDS(p=sp, stationary_p=True, inital_seed=self._init_seed)
        return self._visible_state(), {}

    def step(self, action, intended_action=None):
        self._elapsed_steps += 1

        intended = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        # Add actuator noise: executed = intended + Gaussian noise
        noise = self.np_random.normal(0.0, self.actuator_noise_std, size=3)
        executed = np.clip(intended + noise, -1.0, 1.0)

        self._last_intended = intended.copy()
        self._last_actual = executed.copy()

        self._ids.step(executed)

        obs = self._visible_state()
        raw_cost = float(self._ids.state["cost"])
        # Normalize reward to roughly [-1, 0] range for UCB algorithms
        reward = -raw_cost / self.reward_scale
        terminated = False
        truncated = self._elapsed_steps >= self.max_episode_steps
        info = {
            "cost": raw_cost,
            "intended_action": intended.copy(),
            "executed_action": executed.copy(),
        }

        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    #  Helpers
    # ------------------------------------------------------------------
    def _visible_state(self):
        """Return the 6-d visible observation vector."""
        return np.array(
            [
                self._ids.state["p"],
                self._ids.state["v"],
                self._ids.state["g"],
                self._ids.state["h"],
                self._ids.state["f"],
                self._ids.state["c"],
            ],
            dtype=np.float32,
        )

    def action(self):
        obs = self.observation()
        return self.policy(obs, self.current_setpoint)

    def observation(self):
        return self._visible_state()

    def render(self):
        pass

    def close(self):
        pass

    # ------------------------------------------------------------------
    #  Causal graph
    # ------------------------------------------------------------------
    @property
    def get_graph(self):
        nodes = [
            {"name": "S", "label": "State"},
            {"name": "X", "label": "Action"},
            {"name": "Y", "label": "Reward"},
            {"name": "S'", "label": "Next State"},
        ]
        edges = [
            {"from_": "S", "to_": "X", "type_": "directed"},
            {"from_": "S", "to_": "Y", "type_": "directed"},
            {"from_": "X", "to_": "Y", "type_": "directed"},
            {"from_": "S", "to_": "S'", "type_": "directed"},
            {"from_": "X", "to_": "S'", "type_": "directed"},
            {"from_": "X", "to_": "S'", "type_": "bidirected"},
        ]
        return Graph(nodes=nodes, edges=edges)


class IndustrialBenchmarkPCH(PCH):
    """PCH wrapper exposing see() / do() for the Industrial Benchmark."""

    def __init__(self, **kwargs):
        task = kwargs.pop("task", Task())
        self.env = IndustrialBenchmarkSCM(**kwargs)
        super().__init__(env=self.env, task=task)

    def see(self, see_policy=None):
        if see_policy is not None:
            a = see_policy(self.env.observation())
        else:
            a = self.env.action()
        o, r, term, trunc, info = self.env.step(a)
        info["intended_action"] = info.get("intended_action", a)
        info["executed_action"] = info.get("executed_action", a)
        return o, r, term, trunc, info

    def do(self, do_policy):
        intended = do_policy(self.env.observation())
        o, r, term, trunc, info = self.env.step(intended)
        # step() adds noise, so executed_action is already in info
        info["intended_action"] = info.get("intended_action", intended)
        info["executed_action"] = info.get("executed_action", intended)
        return o, r, term, trunc, info

    def ctf_do(self, ctf_policy):
        intuition = self.env.action()
        intended = ctf_policy(self.env.observation(), intuition)
        obs, r, terminated, truncated, info = self.env.step(intended)
        info["intuition_action"] = np.asarray(intuition, dtype=np.float32).copy()
        info["intended_action"] = info.get("intended_action", intended)
        info["executed_action"] = info.get("executed_action", intended)
        return obs, r, terminated, truncated, info


class IBDiscretiser:
    """Discretise the 6-d continuous observation space into bins."""

    def __init__(self, bins_per_dim: int = 5):
        self.bins_per_dim = bins_per_dim
        self.num_dims = 6

        self.obs_low = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.obs_high = np.array([100.0, 100.0, 100.0, 100.0, 1000.0, 1000.0], dtype=np.float32)

        self.bin_edges = []
        for i in range(self.num_dims):
            edges = np.linspace(self.obs_low[i], self.obs_high[i], bins_per_dim + 1)
            self.bin_edges.append(edges)

        self._n_states = bins_per_dim**self.num_dims

    def __call__(self, obs: np.ndarray) -> int:
        obs = np.asarray(obs, dtype=np.float32)
        idx = 0
        for i in range(self.num_dims):
            clipped = np.clip(obs[i], self.obs_low[i], self.obs_high[i])
            if self.bins_per_dim == 1:
                bin_i = 0
            else:
                thresholds = self.bin_edges[i][1:-1]
                bin_i = int(np.digitize(clipped, thresholds))
            idx = idx * self.bins_per_dim + bin_i
        return idx

    @property
    def n_states(self) -> int:
        return self._n_states


class ActionDiscretiser:
    """Map discrete action indices to discretised continuous actions.

    By default uses 27 actions (3 per steering dimension: {-1, 0, 1}).
    Set coarse=True for 8 actions (2 per dimension: {-1, 1}).
    """

    def __init__(self, coarse: bool = False):
        self.coarse = coarse
        self.actions = []
        if coarse:
            for v in [-1, 1]:
                for g in [-1, 1]:
                    for s in [-1, 1]:
                        self.actions.append(np.array([v, g, s], dtype=np.float32))
        else:
            for v in [-1, 0, 1]:
                for g in [-1, 0, 1]:
                    for s in [-1, 0, 1]:
                        self.actions.append(np.array([v, g, s], dtype=np.float32))
        self.n_actions = len(self.actions)

    def __call__(self, idx: int) -> np.ndarray:
        return self.actions[idx].copy()

    def to_idx(self, action: np.ndarray) -> int:
        action = np.asarray(action, dtype=np.float64)
        values = [-1, 1] if self.coarse else [-1, 0, 1]

        def nearest(val, options):
            return min(options, key=lambda o: abs(val - o))

        v = nearest(np.clip(action[0], -1, 1), values)
        g = nearest(np.clip(action[1], -1, 1), values)
        s = nearest(np.clip(action[2], -1, 1), values)

        # Find index
        for i, a in enumerate(self.actions):
            if a[0] == v and a[1] == g and a[2] == s:
                return i
        return 0
