from abc import ABC, abstractmethod
from pathlib import Path

import torch

from config import Config


class BaseAgent(ABC):
    def __init__(self, obs_dim: int, action_dim: int, config: Config) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.config = config
        self.device = torch.device(config.device)

    @abstractmethod
    def select_action(self, obs, training: bool = True) -> int:
        """Choose an action given an observation."""

    @abstractmethod
    def update(self, transitions=None) -> dict[str, float]:
        """Run one learning step. Returns metrics dict (e.g. {"loss": 0.5})."""

    @abstractmethod
    def on_episode_end(self, episode: int) -> None:
        """Hook called after every episode (epsilon decay, target sync, etc.)."""

    @property
    def is_off_policy(self) -> bool:
        return False

    def save(self, path: str | Path) -> None:
        """Override to persist model weights."""

    def load(self, path: str | Path) -> None:
        """Override to load model weights."""
