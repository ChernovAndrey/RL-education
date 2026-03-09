"""DQN Agent — fill in the TODOs to implement Deep Q-Network."""

from agents.base_agent import BaseAgent
from config import Config
from replay_buffer import ReplayBuffer, batch_transitions
from torch import nn
import numpy as np
import torch


class DQNAgent(BaseAgent):
    """Off-policy DQN agent.

    You need to implement:
    1. __init__: Build Q-network and target network (identical architectures).
       Set up the optimizer and store the replay buffer reference.
    2. select_action: Epsilon-greedy action selection.
       - With probability epsilon, pick a random action.
       - Otherwise, pick argmax Q(obs, ·) from the Q-network.
    3. update: Sample a batch from the replay buffer, compute TD loss, backprop.
       - Use batch_transitions() helper to convert samples to tensors.
       - TD target: r + gamma * max_a' Q_target(s', a') * (1 - done)
       - Loss: MSE between Q(s, a) and TD target.
    4. on_episode_end: Decay epsilon and periodically sync the target network.
    """

    is_off_policy = True

    def __init__(
            self, obs_dim: int, action_dim: int, config: Config, replay_buffer: ReplayBuffer
    ) -> None:
        super().__init__(obs_dim, action_dim, config)
        self.replay_buffer = replay_buffer
        self.epsilon = config.epsilon_start
        self.hidden_dim = 128
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.config = config
        # TODO: Build Q-network (e.g. 2-layer MLP: obs_dim -> 128 -> 128 -> action_dim)
        # self.q_net = ...
        self.q_net = nn.Sequential(nn.Linear(obs_dim, self.hidden_dim),
                                   nn.ReLU(),
                                   nn.Linear(self.hidden_dim, self.hidden_dim),
                                   nn.ReLU(),
                                   nn.Linear(self.hidden_dim, self.action_dim))
        # TODO: Build target network (same architecture, copy weights from q_net)
        self.target_net = nn.Sequential(nn.Linear(obs_dim, self.hidden_dim),
                                        nn.ReLU(),
                                        nn.Linear(self.hidden_dim, self.hidden_dim),
                                        nn.ReLU(),
                                        nn.Linear(self.hidden_dim, self.action_dim))
        self.target_net.load_state_dict(self.q_net.state_dict())

        # TODO: Set up optimizer (e.g. Adam with config.dqn_lr)
        # self.optimizer = ...
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.config.dqn_lr)
        # raise NotImplementedError("TODO: Implement DQNAgent.__init__")

    def select_action(self, obs, training: bool = True) -> int:
        # TODO: Implement epsilon-greedy action selection
        # If training and random() < epsilon: return random action
        # Else: return argmax Q(obs, ·) — remember to use torch.no_grad()
        # raise NotImplementedError("TODO: Implement DQNAgent.select_action")
        if training and torch.rand(1) < self.epsilon:
            action = torch.randint(0, self.action_dim, (1,))
        else:
            obs = torch.tensor(obs, dtype=torch.float32)
            action = self.q_net(obs).argmax(-1)
        return action.detach().item()

    def update(self, transitions=None) -> dict[str, float]:
        # TODO: Sample batch from self.replay_buffer
        # batch = self.replay_buffer.sample(self.config.batch_size)
        # data = batch_transitions(batch, self.device)
        #
        # Compute current Q values: q_net(obs).gather(1, action)
        # Compute target: reward + gamma * target_net(next_obs).max(1).values * (1 - done)
        # Loss = MSE(current_q, target)
        # Backprop and optimizer step
        #
        # Return {"loss": loss.item()}
        if transitions is None:
            batch = self.replay_buffer.sample(self.config.batch_size)
            data = batch_transitions(batch, self.device)
            q_values = self.q_net(data['obs']).gather(-1, data['action'].unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                target_q_values = data['reward'] + self.config.dqn_gamma * (
                    self.target_net(data['next_obs']).max(-1).values * (1 - data['done']))
            loss = ((q_values - target_q_values)**2).mean()

            self.optimizer.zero_grad()  # clear old gradients
            loss.backward()  # compute gradients with backprop
            self.optimizer.step()  # update weights
            return {'loss': loss.item()}
        else:
            assert False, "DQN is an off-policy agent"

    def on_episode_end(self, episode: int) -> None:
        # TODO: Decay epsilon
        # self.epsilon = max(self.config.epsilon_end, self.epsilon * self.config.epsilon_decay)
        #
        # TODO: Sync target network every target_update_freq episodes
        # if episode % self.config.target_update_freq == 0:
        #     self.target_net.load_state_dict(self.q_net.state_dict())
        # raise NotImplementedError("TODO: Implement DQNAgent.on_episode_end")
        self.epsilon = max(self.config.epsilon_end, self.epsilon*self.config.epsilon_decay)
        if episode % self.config.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
