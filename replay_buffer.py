from collections import deque
from dataclasses import dataclass
import random

import numpy as np
import torch


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self._buffer: deque[Transition] = deque(maxlen=capacity)

    def push(self, transition: Transition) -> None:
        self._buffer.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        return random.sample(list(self._buffer), batch_size)

    def __len__(self) -> int:
        return len(self._buffer)


def batch_transitions(
    transitions: list[Transition], device: torch.device
) -> dict[str, torch.Tensor]:
    """Convert a list of Transitions into a dict of batched tensors.

    Returns dict with keys: obs, action, reward, next_obs, done —
    each a tensor on the given device.
    """
    return {
        "obs": torch.tensor(
            np.array([t.obs for t in transitions]), dtype=torch.float32, device=device
        ),
        "action": torch.tensor(
            [t.action for t in transitions], dtype=torch.long, device=device
        ),
        "reward": torch.tensor(
            [t.reward for t in transitions], dtype=torch.float32, device=device
        ),
        "next_obs": torch.tensor(
            np.array([t.next_obs for t in transitions]),
            dtype=torch.float32,
            device=device,
        ),
        "done": torch.tensor(
            [t.done for t in transitions], dtype=torch.float32, device=device
        ),
    }
