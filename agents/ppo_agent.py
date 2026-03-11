"""PPO Agent — fill in the TODOs to implement Proximal Policy Optimization."""

from agents.base_agent import BaseAgent
from config import Config
from torch import nn
import torch
from torch.distributions import Categorical
import torch.nn.functional as F
import numpy as np

class PPOAgent(BaseAgent):
    """On-policy PPO (Proximal Policy Optimization) agent.

    PPO improves on REINFORCE by:
    - Using a value function (critic) as a baseline to reduce variance.
    - Reusing collected trajectories for multiple gradient steps via clipped objective.
    - Clipping the probability ratio to prevent destructively large policy updates.

    You need to implement:
    1. __init__: Build an actor network (policy) and a critic network (value function).
       Set up optimizers and storage for trajectories.
    2. select_action: Sample from the actor's Categorical distribution.
       - Store log_prob, value estimate, and the state for later use.
    3. update: Called at the end of each episode with collected transitions.
       - Compute discounted returns (or GAE advantages).
       - Compute advantages: A_t = G_t - V(s_t)
       - For K epochs over the collected data:
         a. Recompute action log_probs and values for stored states.
         b. Compute probability ratio: r_t = exp(log_prob_new - log_prob_old)
         c. Clipped surrogate loss: min(r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t)
         d. Value loss: MSE between V(s_t) and G_t
         e. Total loss = -actor_loss + value_coef * value_loss
       - Backprop and optimizer step.
    4. on_episode_end: Clear stored trajectory data for the next episode.
    """

    def __init__(self, obs_dim: int, action_dim: int, config: Config) -> None:
        super().__init__(obs_dim, action_dim, config)
        self.log_probs: list = []
        self.values: list = []
        self.states: list = []
        self.actions: list = []

        self.config = config
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        self.hidden_size = 128
        self.clip_ratio = 0.2

        # TODO: Build actor network (policy) — same architecture as REINFORCE
        # (e.g. 2-layer MLP: obs_dim -> 128 -> 128 -> action_dim, with softmax output)
        # self.actor = ...
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.action_dim),
        )

        # TODO: Build critic network (value function)
        # (e.g. 2-layer MLP: obs_dim -> 128 -> 128 -> 1)
        # self.critic = ...
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, 1),
        )
        # TODO: Set up optimizer(s) — can use one optimizer for both or separate ones
        # self.optimizer = ...
        self.optimizer = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()),
                                          lr=self.config.ppo_lr)
        # raise NotImplementedError("TODO: Implement PPOAgent.__init__")

    def select_action(self, obs, training: bool = True) -> int:
        # TODO: Forward pass through actor to get action probabilities
        # Forward pass through critic to get V(s)
        # Create a Categorical distribution from the actor output
        # If training:
        #   - Sample an action
        #   - Store: log_prob, value, state, action (needed for PPO's ratio computation)
        # If evaluating: pick the greedy (most probable) action
        # Return the action as an int
        obs = torch.tensor(obs, dtype=torch.float)
        a_logits  = self.actor(obs)
        if training:
            dist = torch.distributions.Categorical(logits=a_logits)
            action_idx = dist.sample()
            self.log_probs.append(dist.log_prob(action_idx))
            baseline = self.critic(obs)
            self.values.append(baseline)
            self.states.append(obs)
            self.actions.append(action_idx)
            return action_idx.item()
        else:
            return torch.argmax(a_logits).item()

        # raise NotImplementedError("TODO: Implement PPOAgent.select_action")

    def update(self, transitions=None) -> dict[str, float]:
        # TODO: Compute discounted returns G_t for each timestep (same as REINFORCE)
        # rewards = [t.reward for t in transitions]
        # returns = []
        # G = 0
        # for r in reversed(rewards):
        #     G = r + self.config.ppo_gamma * G
        #     returns.insert(0, G)
        #
        # Convert stored data to tensors:
        # old_states = torch.stack(self.states)
        # old_actions = torch.tensor(self.actions)
        # old_log_probs = torch.stack(self.log_probs).detach()
        # returns = torch.tensor(returns)
        # old_values = torch.stack(self.values).squeeze().detach()
        #
        # Compute advantages: A_t = G_t - V(s_t), then normalize
        # advantages = returns - old_values
        # advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        #
        # PPO update: K epochs over the same data
        # for _ in range(self.config.ppo_epochs):
        #     Recompute action probs and values for old_states:
        #     new_probs = actor(old_states) -> Categorical -> log_prob(old_actions)
        #     new_values = critic(old_states)
        #
        #     Probability ratio:
        #     ratio = exp(new_log_probs - old_log_probs)
        #
        #     Clipped surrogate:
        #     surr1 = ratio * advantages
        #     surr2 = clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
        #     actor_loss = -min(surr1, surr2).mean()
        #
        #     Value loss:
        #     value_loss = MSE(new_values.squeeze(), returns)
        #
        #     Entropy bonus (encourages exploration, prevents policy collapse):
        #     entropy = dist.entropy().mean()
        #
        #     Total loss and backprop:
        #     loss = actor_loss + value_coef * value_loss - entropy_coef * entropy
        #     optimizer.zero_grad()
        #     loss.backward()
        #     optimizer.step()
        #
        # Return {"actor_loss": ..., "value_loss": ...}
        # raise NotImplementedError("TODO: Implement PPOAgent.update")
        total_loss = []
        actor_loss = []
        critic_loss = []
        entropy_loss = []
        rewards = [t.reward for t in transitions]
        G = 0.0
        returns = []
        for r in reversed(rewards):
            G = r + self.config.ppo_gamma * G
            returns.append(G)
        returns = torch.tensor(list(reversed(returns)), dtype=torch.float)
        for i in range(self.config.ppo_epochs):

            old_log_probs = torch.stack(self.log_probs).detach()
            values = torch.stack(self.values).squeeze().detach()
            states = torch.stack(self.states)
            old_actions = torch.stack(self.actions)

            # calculate advantage
            A = returns - values
            A = (A - A.mean())/A.std()

            new_a_logits = self.actor(states)
            new_dist = Categorical(logits=new_a_logits)
            new_log_probs = new_dist.log_prob(old_actions)
            ratio = torch.exp(new_log_probs - old_log_probs)

            new_baseline = self.critic(states)


            L_clip = -torch.mean(torch.min(A*ratio, torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio)*A))

            L_critic = F.mse_loss(new_baseline.squeeze(), returns)

            new_a = torch.softmax(new_a_logits, dim=-1)
            L_entropy = -torch.sum(new_a * torch.log(new_a + 1e-7))

            L = L_clip + self.config.ppo_value_coef * L_critic - self.config.ppo_entropy_coef * L_entropy

            self.optimizer.zero_grad()
            L.backward()
            self.optimizer.step()
            total_loss.append(L.item())
            actor_loss.append(L_clip.item())
            critic_loss.append(L_critic.item())
            entropy_loss.append(L_entropy.item())
        return {"total_loss": np.mean(total_loss), "actor_loss": np.mean(actor_loss), "critic_loss": np.mean(critic_loss), "entropy_loss": np.mean(entropy_loss)}

    def on_episode_end(self, episode: int) -> None:
        # TODO: Clear stored trajectory data
        # self.log_probs = []
        # self.values = []
        # self.states = []
        # self.actions = []
        # raise NotImplementedError("TODO: Implement PPOAgent.on_episode_end")
        self.log_probs = []
        self.values = []
        self.states = []
        self.actions = []