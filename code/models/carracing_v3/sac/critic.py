import torch
import torch.nn as nn

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        
        # CNN feature extractor for 96x96x3 images
        self.conv1 = nn.Conv2d(3, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        
        # Calculate size after convolutions
        conv_output_size = 64 * 8 * 8  # 4096
        
        self.fc1 = nn.Linear(conv_output_size + action_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)
        
    def forward(self, state, action):
        # Expect state shape: (batch, 96, 96, 3)
        # Convert to (batch, 3, 96, 96) for PyTorch
        if len(state.shape) == 3:
            state = state.unsqueeze(0)
        if state.shape[-1] == 3:
            state = state.permute(0, 3, 1, 2)
        
        # Normalize pixel values to [0, 1]
        state = state.float() / 255.0
        
        x = torch.relu(self.conv1(state))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = x.reshape(x.size(0), -1)
        
        # Concatenate state features with action
        x = torch.cat([x, action], dim=1)
        
        q = torch.relu(self.fc1(x))
        q = torch.relu(self.fc2(q))
        q = self.fc3(q)
        
        return q
