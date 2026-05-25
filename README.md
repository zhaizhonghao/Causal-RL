# A Policy Causal Hierarchy Framework for Correcting Degraded Industrial Process Controllers

This repository contains the experimental source code for the paper **"A Policy Causal Hierarchy Framework for Correcting Degraded Industrial Process Controllers"**.

## Paper Overview

Continuous industrial processes rely on feedback controllers that degrade over years of service due to actuator wear, sensor drift, and changing operating conditions. We propose using the **Policy Causal Hierarchy (PCH)** as a diagnostic framework for analysing degraded-controller correction:

- **L1 (Observational)**: The agent observes what the degraded controller does, but cannot intervene.
- **L2 (Interventional / do)**: The agent directly forces arbitrary actions, overriding the degraded controller.
- **L3 (Counterfactual / ctf_do)**: The agent observes what the degraded controller *would have done* ($x_{\text{int}}$) while executing its own corrective action ($a_{\text{int}}$).

### Key Findings

1. **Interventional access is the primary value driver.** UCB-Q at L2 consistently improves over degraded L1 control (8.8--43.0% recovery) across three degradation modes and two noise levels.
2. **Counterfactual reasoning is not automatically beneficial.** UCB-VI at L3 fails due to sparse coverage (~4% of the 3D Q-table visited) and a constant degraded-controller intention carrying zero entropy.
3. **L3-lite confirms the bottleneck.** A simplified variant that augments the L2 state with $x_{\text{int}}$ (without planning) performs identically to UCB-Q L2, confirming the uninformative intention signal is the root cause.
4. **Random intervention is a strong baseline.** A per-action analysis reveals that 6 of 8 available actions outperform the degraded controller, making interventional access alone sufficient for substantial recovery.

## Repository Structure

```
├── causal_rl/                     # Core RL algorithms
│   └── algo/
│       └── ctf_do/                # Counterfactual decision making (UCBQ, UCBVI)
├── examples/
│   └── indus/                     # Industrial Benchmark experiments
│       ├── indus_scm.py           # Environment wrapper (PCH interface + discretisation)
│       ├── revision_experiments.py # Main experiment runner (L1/L2/L3 comparison)
│       ├── experiment_l3_lite.py  # L3-lite experiment (state augmentation)
│       ├── diagnose_l3.py         # L3 diagnostic experiments
│       ├── make_new_figures.py    # Generate Figures 6--9
│       ├── regenerate_fig5.py     # Regenerate Figure 5
│       └── outputs/               # Experiment results (JSON) and figures (PDF/PNG)
├── setup.py                       # Package installation
└── README.md                      # (this file)
```

## Reproduction Instructions

### Step 1: Install Dependencies

```bash
# Prerequisites: Python 3.10+ and Git LFS (for CausalGym)
brew install git-lfs        # macOS
# apt install git-lfs       # Ubuntu

# Clone and install CausalGym
cd /path/to/workspace
git clone https://github.com/CausalAILab/causalgym.git
cd causalgym
pip install -e .

# Clone and install this repository
cd /path/to/workspace
git clone https://github.com/zhaizhonghao/Causal-RL.git
cd Causal-RL
pip install -e .
```

### Step 2: Run Experiments

All experiment scripts are in `examples/indus/`. The total runtime is approximately 5--10 minutes on a modern laptop.

#### Main Validation Experiment (Table I, Figure 5)

Runs UCB-Q L2, UCB-VI L3, Q-learning, Random do, and L1 degraded baselines across 3 degradation types × 2 noise levels × 5 seeds:

```bash
cd examples/indus
python revision_experiments.py
```

Output: `outputs/revision_results.json` and `outputs/fig5_revision_validation.pdf`

#### L3-lite Experiment (State Augmentation without Planning)

Isolates the effect of intention information from the effect of planning:

```bash
cd examples/indus
python experiment_l3_lite.py
```

Output: `outputs/l3_lite_results.json`

#### L3 Diagnostic Experiments (Figure 6)

Measures tuple coverage, intention entropy, Bellman residual convergence, and planning sweep ablation:

```bash
cd examples/indus
python diagnose_l3.py
```

Output: `outputs/l3_diagnostics.json`

#### Generate Supplementary Figures (Figures 7--9)

```bash
cd examples/indus
python make_new_figures.py
```

Output: `outputs/fig7_seed_variability.pdf`, `outputs/fig8_training_curves.pdf`, `outputs/fig9_method_comparison.pdf`

### Step 3: Interpret Results

| Method | Description | Typical Eval Return (stuck_max, σ=0) |
|--------|-------------|--------------------------------------|
| L1 degraded | Degraded controller only | −21.5 |
| Random do | Uniform random intervention | −11.0 |
| Q-learning L2-8 | ε-greedy Q-learning | −14.0 |
| UCB-Q L2-8 | UCB exploration with do | −12.2 |
| UCB-Q L3-lite | UCB-Q with x_int state augmentation | −12.2 |
| UCB-VI L3-8 | 3D table with model-based planning | −21.3 |

All evaluation returns are averaged over 120 rollouts. Higher (less negative) is better. The optimal return for this benchmark is approximately −10.0 (theoretical best under H=30).

### Key Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| K | 2 | State discretisation bins per dimension |
| S | 64 | Discrete states (2⁶) |
| \|A\| | 8 | Action space ({−1,1}³) |
| H | 30 | Episode horizon |
| Training episodes | 800 | Per seed |
| Evaluation rollouts | 120 | Per trained policy |
| Seeds | 5 | 42, 123, 456, 789, 2024 |
| UCB δ | 0.1 | Exploration confidence parameter |
| Q-learning ε | 0.1 | Exploration rate |
| Planning sweeps | 3 | UCB-VI value iteration sweeps |
| Actuator noise ση | {0, 0.15} | Gaussian noise std |

## Degradation Scenarios

Three degraded controller types are evaluated:

1. **Stuck maximum**: Controller mechanically locked at [1, 1, 1]
2. **Partial saturation**: First and third channels saturated high [1, −1, 1]
3. **State-dependent bias**: Regime switching based on process variables (o₁ < 50 or o₃ < 50 → [1, 1, −1]; otherwise [1, −1, 1])

## Citation

```bibtex
@article{zhai2026pch,
  title   = {A Policy Causal Hierarchy Framework for Correcting Degraded Industrial Process Controllers},
  author  = {Zhai, Zhonghao and others},
  journal = {Under review},
  year    = {2026}
}
```

## License

This project is licensed under the terms of the LICENSE file included in this repository.
