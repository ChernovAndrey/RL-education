from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_rewards(
    rewards: list[float],
    window: int = 20,
    title: str = "Training Rewards",
    save_path: str | None = None,
) -> None:
    """Plot raw episode rewards and a rolling average.

    Args:
        rewards: list of per-episode total rewards.
        window: rolling average window size.
        title: plot title.
        save_path: if given, save the figure to this path instead of showing.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    episodes = np.arange(1, len(rewards) + 1)

    ax.plot(episodes, rewards, alpha=0.3, label="Episode reward")

    if len(rewards) >= window:
        rolling = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ax.plot(
            episodes[window - 1 :],
            rolling,
            linewidth=2,
            label=f"Rolling avg ({window})",
        )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
