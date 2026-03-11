"""REINFORCE Agent — fill in the TODOs to implement the REINFORCE algorithm."""

from agents.base_agent import BaseAgent
from config import Config
from torch import nn
import torch
from torch.distributions import Categorical

class REINFORCEAgent(BaseAgent):
    """On-policy REINFORCE (Monte Carlo policy gradient) agent.

    You need to implement:
    1. __init__: Build a policy network that outputs action probabilities.
       Set up the optimizer and a list to store log-probs during an episode.
    2. select_action: Sample an action from the policy's Categorical distribution.
       - During training, store the log_prob for later use in the loss.
       - During evaluation, pick the most probable action (greedy).
    3. update: Receives the episode's transitions. Compute discounted returns,
       then compute the policy gradient loss.
       - G_t = sum_{k=t}^{T} gamma^{k-t} * r_k
       - Loss = -sum_t log_prob_t * G_t
       - Optionally normalize returns (subtract mean, divide by std) for stability.
    4. on_episode_end: Clear stored log-probs for the next episode.
    """

    def __init__(self, obs_dim: int, action_dim: int, config: Config) -> None:
        super().__init__(obs_dim, action_dim, config)
        self.log_probs: list = []

        # TODO: Build policy network (e.g. 2-layer MLP: obs_dim -> 128 -> 128 -> action_dim)
        # Output should be log-softmax or softmax over actions
        # self.policy_net = ...
        self.hidden_size = 128
        self.config = config
        self.policy_net = nn.Sequential(nn.Linear(obs_dim, self.hidden_size),
                                        nn.ReLU(),
                                        nn.Linear(self.hidden_size, self.hidden_size),
                                        nn.ReLU(),
                                        nn.Linear(self.hidden_size, self.action_dim))
        # TODO: Set up optimizer (e.g. Adam with config.reinforce_lr)
        # self.optimizer = ...
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.config.reinforce_lr)

        # raise NotImplementedError("TODO: Implement REINFORCEAgent.__init__")

    def select_action(self, obs, training: bool = True) -> int:
        # TODO: Forward pass through policy network to get action probabilities
        # Create a Categorical distribution from the probabilities
        # If training: sample an action and store the log_prob in self.log_probs
        # If evaluating: pick the greedy (most probable) action
        # Return the action as an int
        # raise NotImplementedError("TODO: Implement REINFORCEAgent.select_action")
        obs = torch.from_numpy(obs).float()
        if training:
            action = self.policy_net(obs)
            action = torch.softmax(action, dim=-1)
            dist = Categorical(probs=action)
            action_index = dist.sample().item()
            self.log_probs.append( dist.log_prob(torch.tensor(action_index)))
            return action_index
        else:
            with torch.no_grad():
                action = self.policy_net(obs)
                return torch.argmax(action, dim=-1).item()




    def update(self, transitions=None) -> dict[str, float]:
        # TODO: Compute discounted returns for each timestep
        # rewards = [t.reward for t in transitions]
        # returns = []
        # G = 0
        # for r in reversed(rewards):
        #     G = r + self.config.reinforce_gamma * G
        #     returns.insert(0, G)
        #
        # Normalize returns (optional but recommended)
        # Compute loss = -sum(log_prob * G_t)
        # Backprop and optimizer step
        #
        # Return {"loss": loss.item()}
        # raise NotImplementedError("TODO: Implement REINFORCEAgent.update")
        rewards = [t.reward for t in transitions]
        G = 0
        returns = []
        for r in reversed(rewards):
            G = r + self.config.reinforce_gamma * G
            returns.append(G)
        returns = torch.tensor(returns[::-1]).float()
        returns = (returns - returns.mean()) / (returns.std() + 1e-5)

        loss = -torch.sum(torch.stack(self.log_probs) * returns)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return {"loss": loss.item()}




    def on_episode_end(self, episode: int) -> None:
        # TODO: Clear log_probs for next episode
        # self.log_probs = []
        # raise NotImplementedError("TODO: Implement REINFORCEAgent.on_episode_end")
        self.log_probs = []