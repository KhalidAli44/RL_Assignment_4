from agents.base_agent import BaseAgent
from models.lunarlander_v3.td3.actor import Actor
from models.lunarlander_v3.td3.critic import Critic
from utils.defs import Transition
from utils.replay_memory import ReplayMemory

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

class TD3Agent(BaseAgent):
    def __init__(self, state_dim, action_dim, max_action, config):
        
        self.actor = Actor(state_dim, action_dim, max_action)
        self.actor_target = Actor(state_dim, action_dim, max_action)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config["Actor LR"])
        
        self.critic_1 = Critic(state_dim, action_dim)
        self.critic_1_target = Critic(state_dim, action_dim)
        self.critic_1_target.load_state_dict(self.critic_1.state_dict())
        self.critic_1_optimizer = optim.Adam(
            self.critic_1.parameters(), lr=config["Critic LR"]
        )

        self.critic_2 = Critic(state_dim, action_dim)
        self.critic_2_target = Critic(state_dim, action_dim)
        self.critic_2_target.load_state_dict(self.critic_2.state_dict())
        self.critic_2_optimizer = optim.Adam(
            self.critic_2.parameters(), lr=config["Critic LR"]
        )

        self.replay_memory = ReplayMemory(config["Replay Memory Size"])
        self.batch_size = config["Batch Size"]
        self.discount_factor = config["Discount Factor"]
        self.max_action = max_action
        self.update_frequency = config["Update Frequency"]
        self.training_start = config["Training Start"]
        
        # TD3-specific hyperparameters
        self.policy_delay = config.get("Policy Delay", 2)
        self.policy_noise = config.get("Policy Noise", 0.2)
        self.noise_clip = config.get("Noise Clip", 0.5)
        self.exploration_noise = config.get("Exploration Noise", 0.1)
        
        self.tau = 0.005
        self.total_iterations = 0

    def select_action(self, state, test=False):
        
        state = torch.FloatTensor(state).unsqueeze(0)
        action = self.actor(state)
        
        if not test:
            # Add exploration noise during training
            noise = torch.randn_like(action) * self.exploration_noise
            action = action + noise
            action = torch.clamp(action, -self.max_action, self.max_action)
        
        return action.detach().cpu().numpy()[0]

    def store_transition(self, state, action, next_state, reward, done):
        self.replay_memory.push(state, action, next_state, reward, done)

    def _soft_update_targets(self):
        
        with torch.no_grad():
            for target_param, param in zip(
                self.critic_1_target.parameters(), self.critic_1.parameters()
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1.0 - self.tau) * target_param.data
                )

            for target_param, param in zip(
                self.critic_2_target.parameters(), self.critic_2.parameters()
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1.0 - self.tau) * target_param.data
                )
            
            for target_param, param in zip(
                self.actor_target.parameters(), self.actor.parameters()
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1.0 - self.tau) * target_param.data
                )

    def update(self):
        
        if len(self.replay_memory) < self.training_start:
            return 0.0, 0.0, 0.0
        
        self.total_iterations += 1
        
        transitions = self.replay_memory.sample(self.batch_size)
        batch = Transition(*zip(*transitions))

        state_batch = torch.from_numpy(np.array(batch.state)).float()
        action_batch = torch.from_numpy(np.array(batch.action)).float()
        next_state_batch = torch.from_numpy(np.array(batch.next_state)).float()
        reward_batch = torch.from_numpy(np.array(batch.reward)).unsqueeze(1).float()
        done_batch = torch.from_numpy(np.array(batch.done)).unsqueeze(1).float()

        with torch.no_grad():
            # Select action with target policy and add clipped noise
            noise = torch.randn_like(action_batch) * self.policy_noise
            noise = torch.clamp(noise, -self.noise_clip, self.noise_clip)
            
            next_action = self.actor_target(next_state_batch) + noise
            next_action = torch.clamp(next_action, -self.max_action, self.max_action)
            
            # Compute target Q-values
            target_q1 = self.critic_1_target(next_state_batch, next_action)
            target_q2 = self.critic_2_target(next_state_batch, next_action)
            target_q = torch.min(target_q1, target_q2)
            
            target_q = reward_batch + (1.0 - done_batch) * self.discount_factor * target_q

        # Update critics
        current_q1 = self.critic_1(state_batch, action_batch)
        current_q2 = self.critic_2(state_batch, action_batch)

        critic_1_loss = F.mse_loss(current_q1, target_q)
        critic_2_loss = F.mse_loss(current_q2, target_q)

        self.critic_1_optimizer.zero_grad()
        critic_1_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_1.parameters(), 1.0)
        self.critic_1_optimizer.step()

        self.critic_2_optimizer.zero_grad()
        critic_2_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_2.parameters(), 1.0)
        self.critic_2_optimizer.step()

        # Delayed policy updates
        actor_loss = None
        if self.total_iterations % self.policy_delay == 0:
            # Compute actor loss
            actor_action = self.actor(state_batch)
            actor_loss = -self.critic_1(state_batch, actor_action).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()

            # Soft update target networks
            self._soft_update_targets()
            
            actor_loss = actor_loss.item()

        return actor_loss, critic_1_loss.item(), critic_2_loss.item()

    def save(self, filename):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "actor_target": self.actor_target.state_dict(),
                "critic_1": self.critic_1.state_dict(),
                "critic_1_target": self.critic_1_target.state_dict(),
                "critic_2": self.critic_2.state_dict(),
                "critic_2_target": self.critic_2_target.state_dict(),
            },
            filename,
        )

    def load(self, filename):
        checkpoint = torch.load(filename, map_location=torch.device("cpu"))

        self.actor.load_state_dict(checkpoint["actor"])
        self.critic_1.load_state_dict(checkpoint["critic_1"])
        self.critic_2.load_state_dict(checkpoint["critic_2"])

        if "actor_target" in checkpoint:
            self.actor_target.load_state_dict(checkpoint["actor_target"])
        else:
            self.actor_target.load_state_dict(self.actor.state_dict())
            
        if "critic_1_target" in checkpoint and "critic_2_target" in checkpoint:
            self.critic_1_target.load_state_dict(checkpoint["critic_1_target"])
            self.critic_2_target.load_state_dict(checkpoint["critic_2_target"])
        else:
            self.critic_1_target.load_state_dict(self.critic_1.state_dict())
            self.critic_2_target.load_state_dict(self.critic_2.state_dict())
