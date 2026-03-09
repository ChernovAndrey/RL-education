import random

import gymnasium as gym
import numpy as np
import torch

from agents import BaseAgent
from config import Config
from env_wrapper import CartPoleEnv
from replay_buffer import ReplayBuffer, Transition
from visualizer import plot_rewards


class Trainer:
    def __init__(
        self,
        agent: BaseAgent,
        env: CartPoleEnv,
        config: Config,
        replay_buffer: ReplayBuffer | None = None,
    ) -> None:
        self.agent = agent
        self.env = env
        self.config = config
        self.replay_buffer = replay_buffer

    def train(self) -> list[float]:
        """Run the training loop. Returns list of per-episode rewards."""
        cfg = self.config

        # Seed for reproducibility
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

        rewards: list[float] = []

        for episode in range(1, cfg.num_episodes + 1):
            obs = self.env.reset()
            episode_transitions: list[Transition] = []
            done = False

            while not done:
                action = self.agent.select_action(obs, training=True)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                transition = Transition(obs, action, reward, next_obs, done)

                if self.agent.is_off_policy:
                    # Off-policy: store in buffer, learn every step
                    assert self.replay_buffer is not None
                    self.replay_buffer.push(transition)
                    if len(self.replay_buffer) >= cfg.batch_size:
                        self.agent.update()
                else:
                    # On-policy: collect transitions for end-of-episode update
                    episode_transitions.append(transition)

                obs = next_obs

            # On-policy update at episode end
            if not self.agent.is_off_policy:
                self.agent.update(episode_transitions)

            self.agent.on_episode_end(episode)
            ep_reward = self.env.episode_reward
            rewards.append(ep_reward)

            # Logging
            if episode % cfg.log_interval == 0:
                recent = rewards[-cfg.log_interval :]
                avg = sum(recent) / len(recent)
                print(f"Episode {episode:4d} | Reward: {ep_reward:6.1f} | Avg({cfg.log_interval}): {avg:6.1f}")

            # Periodic plot
            if episode % cfg.plot_interval == 0:
                algo = "off_policy" if self.agent.is_off_policy else "on_policy"
                plot_rewards(
                    rewards,
                    title=f"Training — episode {episode}",
                    save_path=f"{cfg.plot_dir}/{algo}_ep{episode}.png",
                )

        return rewards

    def evaluate(self, num_episodes: int = 10) -> float:
        """Run greedy evaluation and return mean reward."""
        total = 0.0
        for _ in range(num_episodes):
            obs = self.env.reset()
            done = False
            while not done:
                action = self.agent.select_action(obs, training=False)
                obs, _, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
            total += self.env.episode_reward
        mean = total / num_episodes
        print(f"Evaluation over {num_episodes} episodes: mean reward = {mean:.1f}")
        return mean

    def record_video(self, save_dir: str = "videos", name_prefix: str = "agent") -> None:
        """Record a single episode as an mp4 video."""
        rec_env = gym.make(self.config.env_name, render_mode="rgb_array")
        rec_env = gym.wrappers.RecordVideo(
            rec_env, video_folder=save_dir, name_prefix=name_prefix,
            episode_trigger=lambda _: True,
        )
        obs, _ = rec_env.reset()
        done = False
        total_reward = 0.0
        while not done:
            action = self.agent.select_action(obs, training=False)
            obs, reward, terminated, truncated, _ = rec_env.step(action)
            total_reward += reward
            done = terminated or truncated
        rec_env.close()
        print(f"Video saved to {save_dir}/ (reward: {total_reward:.0f})")
