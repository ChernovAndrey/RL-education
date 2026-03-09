import gymnasium as gym
import numpy as np


class CartPoleEnv:
    def __init__(self, env_name: str = "CartPole-v1", seed: int = 42) -> None:
        self._env = gym.make(env_name)
        self._seed = seed
        self._episode_reward = 0.0

    @property
    def obs_dim(self) -> int:
        return self._env.observation_space.shape[0]

    @property
    def action_dim(self) -> int:
        return self._env.action_space.n

    @property
    def episode_reward(self) -> float:
        return self._episode_reward

    def reset(self) -> np.ndarray:
        obs, _ = self._env.reset(seed=self._seed)
        self._seed += 1  # increment so each episode gets a unique but reproducible seed
        self._episode_reward = 0.0
        return obs

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        obs, reward, terminated, truncated, info = self._env.step(action)
        self._episode_reward += reward
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        self._env.close()
