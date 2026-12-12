# K-Armed Bandit 🎰

A small reinforcement-learning experiment on the classic **k-armed bandit** problem: an agent repeatedly chooses between arms with unknown reward distributions, balancing **exploration** of uncertain arms against **exploitation** of the arm that currently looks best.

## What's here

| File | Purpose |
|---|---|
| `bandit.py` | The `Bandit` class: each arm has a true mean (default 10, plus a random offset in [−3, 3]) and variance (default 3); `pull()` samples a Gaussian reward. Also contains violin-plot helpers for the reward distributions. |
| `environment.py` | The experiment script (entry point): builds 11 bandits — 10 default arms plus one stronger arm (mean 15, variance 4) — and runs an ε-greedy agent (ε = 0.1) for 500 iterations, with action values initialised optimistically at 20.0 and updated by sample averaging (PyTorch tensors). |
| `bandit_reward_distribution.png` | Violin plot of the arms' reward distributions |
| `bandit_sampled_reward_distribution.png` | Violin plot of sampled rewards |

## Reward distributions

![Reward distribution per arm](bandit_reward_distribution.png)

![Sampled reward distribution](bandit_sampled_reward_distribution.png)

## Run it

```bash
pip install numpy torch pandas seaborn matplotlib
python environment.py
```

The script prints the chosen arm and its reward at each iteration, and shows the reward-distribution plot at the end.

## Stack

Python · NumPy · PyTorch · pandas · seaborn · Matplotlib
