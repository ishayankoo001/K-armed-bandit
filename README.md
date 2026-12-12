# K-Armed Bandit 🎰

A small reinforcement-learning study of the classic **k-armed bandit** problem (Sutton & Barto, Chapter 2): an agent repeatedly chooses between k slot machines with unknown reward distributions, balancing **exploration** of uncertain arms against **exploitation** of the arm that currently looks best.

## What's here

| File | Purpose |
|---|---|
| `environment.py` | The bandit environment: arm reward distributions and sampling |
| `bandit.py` | The agent and experiment runner (ε-greedy action selection with incremental value updates) |
| `bandit_reward_distribution.png` | True reward distribution of each arm |
| `bandit_sampled_reward_distribution.png` | Sampled rewards observed during runs |

## Reward distributions

![True reward distribution per arm](bandit_reward_distribution.png)

![Sampled reward distribution](bandit_sampled_reward_distribution.png)

## Run it

```bash
pip install numpy matplotlib
python bandit.py
```

## What it shows

- How ε-greedy exploration trades short-term reward for information about the arms
- How sample-average value estimates converge towards the true arm means as pulls accumulate
- Why a purely greedy agent can lock onto a suboptimal arm early and never recover

## Stack

Python · NumPy · Matplotlib
