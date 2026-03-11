from dataclasses import dataclass


@dataclass
class Config:
    # Environment
    env_name: str = "CartPole-v1"
    num_episodes: int = 500
    seed: int = 42
    device: str = "cpu"

    # Logging / plotting
    log_interval: int = 10
    plot_interval: int = 50
    plot_dir: str = "plots"

    # DQN-specific
    buffer_capacity: int = 10_000
    batch_size: int = 64
    dqn_gamma: float = 0.99
    dqn_lr: float = 1e-3
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995
    target_update_freq: int = 10

    # REINFORCE-specific
    reinforce_gamma: float = 0.99
    reinforce_lr: float = 1e-3

    # PPO-specific
    ppo_gamma: float = 0.99
    ppo_lr: float = 3e-4
    ppo_clip_eps: float = 0.2
    ppo_epochs: int = 4
    ppo_value_coef: float = 0.5
    ppo_entropy_coef: float = 0.01
