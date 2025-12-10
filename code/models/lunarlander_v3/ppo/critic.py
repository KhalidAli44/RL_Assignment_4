import torch
import torch.nn as nn

class Critic(nn.Module):
    def __init__(self, state_dim):
        super(Critic, self).__init__()
        
        self.l1 = nn.Linear(state_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, 1)
        
    def forward(self, state):
        v = nn.ReLU()(self.l1(state))
        v = nn.ReLU()(self.l2(v))
        v = self.l3(v)
        
        return v
