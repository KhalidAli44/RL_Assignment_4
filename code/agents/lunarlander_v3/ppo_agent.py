from agents.base_agent import BaseAgent
from models.lunarlander_v3.ppo.actor import Actor
from models.lunarlander_v3.ppo.critic import Critic
from utils.defs import Transition

from torch.distributions import Normal
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

class PPOAgent(BaseAgent):
    def __init__(self, state_dim, action_dim, max_action, config):
        
        self.actor = Actor(state_dim, action_dim, max_action)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config["Actor LR"])
        
        self.critic = Critic(state_dim)
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(), lr=config["Critic LR"]
        )

        self.max_action = max_action
        self.update_frequency = config["Update Frequency"]
        self.discount_factor = config["Discount Factor"]
        self.gae_lambda = config.get("GAE Lambda", 0.95)
        self.clip_epsilon = config.get("Clip Epsilon", 0.2)
        self.ppo_epochs = config.get("PPO Epochs", 10)
        self.batch_size = config.get("Batch Size", 64)
        
        # PPO uses on-policy data, so we store trajectories in order
        self.trajectory = []
        self.log_probs = []
        self.values = []

    def select_action(self, state, test=False):
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        
        with torch.no_grad():
            mean, std = self.actor(state_tensor)
            value = self.critic(state_tensor)
        
        if test:
            action = mean
        else:
            normal = Normal(mean, std)
            action = normal.sample()
            log_prob = normal.log_prob(action).sum(dim=-1)
            
            # Store for training
            self.log_probs.append(log_prob.item())
            self.values.append(value.squeeze().item())
        
        return action.detach().cpu().numpy()[0]

    def store_transition(self, state, action, next_state, reward, done):
        self.trajectory.append(Transition(state, action, next_state, reward, done))

    def _compute_gae(self, next_state):
        """Compute Generalized Advantage Estimation"""
        
        # Get value of next state
        with torch.no_grad():
            next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)
            next_value = self.critic(next_state_tensor).squeeze().item()
        
        advantages = []
        gae = 0
        
        # Compute advantages in reverse order
        for t in reversed(range(len(self.trajectory))):
            if t == len(self.trajectory) - 1:
                next_val = next_value if not self.trajectory[t].done else 0
            else:
                next_val = self.values[t + 1] if not self.trajectory[t].done else 0
            
            delta = self.trajectory[t].reward + self.discount_factor * next_val - self.values[t]
            gae = delta + self.discount_factor * self.gae_lambda * (1 - self.trajectory[t].done) * gae
            advantages.insert(0, gae)
        
        return advantages

    def update(self, next_state=None):
        
        if len(self.trajectory) == 0:
            return 0.0, 0.0
        
        # Compute advantages
        advantages = self._compute_gae(next_state)
        
        # Extract data from trajectory
        states = [t.state for t in self.trajectory]
        actions = [t.action for t in self.trajectory]
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(states))
        actions = torch.FloatTensor(np.array(actions))
        old_log_probs = torch.FloatTensor(np.array(self.log_probs))
        advantages_tensor = torch.FloatTensor(advantages)
        returns = advantages_tensor + torch.FloatTensor(self.values)
        
        # Normalize advantages
        advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std() + 1e-8)
        
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        num_updates = 0
        
        # PPO update for multiple epochs
        for _ in range(self.ppo_epochs):
            # Create mini-batches
            indices = np.arange(len(self.trajectory))
            np.random.shuffle(indices)
            
            for start in range(0, len(self.trajectory), self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Compute current policy log probs
                mean, std = self.actor(batch_states)
                normal = Normal(mean, std)
                new_log_probs = normal.log_prob(batch_actions).sum(dim=-1)
                
                # Compute ratio and clipped objective
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # Update actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()
                
                # Compute critic loss
                values = self.critic(batch_states).squeeze()
                critic_loss = F.mse_loss(values, batch_returns)
                
                # Update critic
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()
                
                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                num_updates += 1
        
        # Clear trajectory buffer
        self.trajectory = []
        self.log_probs = []
        self.values = []
        
        avg_actor_loss = total_actor_loss / num_updates if num_updates > 0 else 0.0
        avg_critic_loss = total_critic_loss / num_updates if num_updates > 0 else 0.0
        
        return avg_actor_loss, avg_critic_loss

    def save(self, filename):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
            },
            filename,
        )

    def load(self, filename):
        checkpoint = torch.load(filename, map_location=torch.device("cpu"))
        
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
