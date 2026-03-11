"""Entry point: uv run main.py <dqn|reinforce|ppo>"""

import sys

from config import Config
from env_wrapper import CartPoleEnv
from replay_buffer import ReplayBuffer
from trainer import Trainer
from visualizer import plot_rewards


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("dqn", "reinforce", "ppo"):
        print("Usage: uv run main.py <dqn|reinforce|ppo>")
        sys.exit(1)

    algo = sys.argv[1]
    config = Config()
    env = CartPoleEnv(config.env_name, config.seed)

    if algo == "dqn":
        from agents import DQNAgent

        buffer = ReplayBuffer(config.buffer_capacity)
        agent = DQNAgent(env.obs_dim, env.action_dim, config, buffer)
        trainer = Trainer(agent, env, config, replay_buffer=buffer)
    elif algo == "reinforce":
        from agents import REINFORCEAgent

        agent = REINFORCEAgent(env.obs_dim, env.action_dim, config)
        trainer = Trainer(agent, env, config)
    else:
        from agents import PPOAgent

        agent = PPOAgent(env.obs_dim, env.action_dim, config)
        trainer = Trainer(agent, env, config)

    print(f"Training {algo.upper()} on {config.env_name} for {config.num_episodes} episodes...")
    rewards = trainer.train()

    # Final plot
    plot_rewards(
        rewards,
        title=f"{algo.upper()} — Final Results",
        save_path=f"{config.plot_dir}/{algo}_final.png",
    )

    # Evaluate
    trainer.evaluate(num_episodes=10)

    # Record video of trained agent
    trainer.record_video(save_dir="videos", name_prefix=algo)
    env.close()


if __name__ == "__main__":
    main()
