# Reinforcement Learning — DQN, REINFORCE & PPO

Educational project implementing classic RL algorithms on CartPole-v1:

- **DQN** (Deep Q-Network) — off-policy, value-based with experience replay and target network
- **REINFORCE** — on-policy, Monte Carlo policy gradient
- **PPO** (Proximal Policy Optimization) — on-policy, actor-critic with clipped surrogate objective

## Setup

```bash
uv sync
```

## Usage

```bash
uv run main.py dqn        # Train DQN agent
uv run main.py reinforce   # Train REINFORCE agent
uv run main.py ppo         # Train PPO agent
```

After training, the script:
1. Saves learning curve plots to `plots/`
2. Runs a 10-episode greedy evaluation
3. Records a video of the trained agent to `videos/`

## Project Structure

```
├── main.py              # Entry point with CLI
├── config.py            # Hyperparameters (dataclass)
├── env_wrapper.py       # CartPole environment wrapper
├── replay_buffer.py     # Experience replay buffer for DQN
├── trainer.py           # Training loop (supports on/off-policy)
├── visualizer.py        # Plotting utilities
└── agents/              # All agent implementations
    ├── base_agent.py    # Abstract agent interface
    ├── dqn_agent.py     # DQN implementation
    ├── reinforce_agent.py  # REINFORCE implementation
    └── ppo_agent.py     # PPO implementation
```

## Dependencies

- Python >= 3.12
- PyTorch >= 2.0
- Gymnasium >= 1.0
- NumPy, Matplotlib, pygame, moviepy
