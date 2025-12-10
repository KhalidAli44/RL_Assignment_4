from agents.base_agent import BaseAgent
from models.lunarlander_v3.sac.actor import Actor
from models.lunarlander_v3.sac.critic import Critic
from utils.defs import Transition
from utils.replay_memory import ReplayMemory

from torch.distributions import Normal
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

class SACAgent(BaseAgent):
    def __init__(self, state_dim, action_dim, max_action, config):
        
        self.actor = Actor(state_dim, action_dim, max_action)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config["Actor LR"])
        
        self.critic_1 = Critic(state_dim, action_dim)
        self.critic_1_optimizer = optim.Adam(
            self.critic_1.parameters(), lr=config["Critic LR"]
        )

        self.critic_2 = Critic(state_dim, action_dim)
        self.critic_2_optimizer = optim.Adam(
            self.critic_2.parameters(), lr=config["Critic LR"]
        )

        self.target_critic_1 = Critic(state_dim, action_dim)
        self.target_critic_2 = Critic(state_dim, action_dim)
        self.target_critic_1.load_state_dict(self.critic_1.state_dict())
        self.target_critic_2.load_state_dict(self.critic_2.state_dict())

        self.replay_memory = ReplayMemory(config["Replay Memory Size"])
        self.batch_size = config["Batch Size"]
        self.discount_factor = config["Discount Factor"]
        self.max_action = max_action
        self.update_frequency = config["Update Frequency"]
        self.training_start = config["Training Start"]
 
        self.target_entropy = -0.5 * action_dim
        self.log_alpha = torch.zeros(1, requires_grad=True)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=config["Actor LR"])

        self.tau = 0.005

    def select_action(self, state, test=False):

        state = torch.FloatTensor(state).unsqueeze(0)
        mean, log_std = self.actor(state)
        std = log_std.exp()

        if test:
            action = torch.tanh(mean) * self.max_action
        else:
            normal = Normal(mean, std)
            z = normal.sample()
            action = torch.tanh(z) * self.max_action

        return action.detach().cpu().numpy()[0]

    def store_transition(self, state, action, next_state, reward, done):
        self.replay_memory.push(state, action, next_state, reward, done)

    def _soft_update_targets(self):
        
        with torch.no_grad():
            for target_param, param in zip(
                self.target_critic_1.parameters(), self.critic_1.parameters()
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1.0 - self.tau) * target_param.data
                )

            for target_param, param in zip(
                self.target_critic_2.parameters(), self.critic_2.parameters()
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1.0 - self.tau) * target_param.data
                )

    def update(self):

        if len(self.replay_memory) < self.training_start:            
            return self.log_alpha.exp().item(), 0.0, 0.0, 0.0
        
        transitions = self.replay_memory.sample(self.batch_size)
        batch = Transition(*zip(*transitions))

        state_batch = torch.from_numpy(np.array(batch.state)).float()
        action_batch = torch.from_numpy(np.array(batch.action)).float()
        next_state_batch = torch.from_numpy(np.array(batch.next_state)).float()
        reward_batch = torch.from_numpy(np.array(batch.reward)).unsqueeze(1).float()
        done_batch = torch.from_numpy(np.array(batch.done)).unsqueeze(1).float()

        with torch.no_grad():
            
            next_mean, next_log_std = self.actor(next_state_batch)
            next_std = next_log_std.exp()
            normal = Normal(next_mean, next_std)
            z = normal.rsample()
            next_action = torch.tanh(z) * self.max_action

            log_prob = normal.log_prob(z) - torch.log(
                1 - torch.tanh(z).pow(2) + 1e-6
            )
            log_prob = log_prob.sum(dim=1, keepdim=True)
 
            target_q1 = self.target_critic_1(next_state_batch, next_action)
            target_q2 = self.target_critic_2(next_state_batch, next_action)
            target_q_min = torch.min(target_q1, target_q2)

            alpha = self.log_alpha.exp()
            target_q = target_q_min - alpha * log_prob

            target_q = reward_batch + (1.0 - done_batch) * self.discount_factor * target_q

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

        self._soft_update_targets()

        mean, log_std = self.actor(state_batch)
        std = log_std.exp()
        normal = Normal(mean, std)
        z = normal.rsample()
        action = torch.tanh(z) * self.max_action

        log_prob = normal.log_prob(z) - torch.log(1 - torch.tanh(z).pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=1, keepdim=True)

        q1_pi = self.critic_1(state_batch, action)
        q2_pi = self.critic_2(state_batch, action)
        q_pi = torch.min(q1_pi, q2_pi)

        alpha_detached = self.log_alpha.exp().detach()
        actor_loss = (alpha_detached * log_prob - q_pi).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()

        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        return (
            self.log_alpha.exp().item(),
            actor_loss.item(),
            critic_1_loss.item(),
            critic_2_loss.item(),
        )

    def save(self, filename):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic_1": self.critic_1.state_dict(),
                "critic_2": self.critic_2.state_dict(),
                "target_critic_1": self.target_critic_1.state_dict(),
                "target_critic_2": self.target_critic_2.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
            },
            filename,
        )

    def load(self, filename):
        checkpoint = torch.load(filename, map_location=torch.device("cpu"))

        self.actor.load_state_dict(checkpoint["actor"])
        self.critic_1.load_state_dict(checkpoint["critic_1"])
        self.critic_2.load_state_dict(checkpoint["critic_2"])

        if "target_critic_1" in checkpoint and "target_critic_2" in checkpoint:
            self.target_critic_1.load_state_dict(checkpoint["target_critic_1"])
            self.target_critic_2.load_state_dict(checkpoint["target_critic_2"])
        else:
            self.target_critic_1.load_state_dict(self.critic_1.state_dict())
            self.target_critic_2.load_state_dict(self.critic_2.state_dict())

        if "log_alpha" in checkpoint:
            self.log_alpha = checkpoint["log_alpha"].clone().requires_grad_(True)
        else:
            self.log_alpha = torch.zeros(1, requires_grad=True)
