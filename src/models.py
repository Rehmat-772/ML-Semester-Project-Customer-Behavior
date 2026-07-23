import torch
import torch.nn as nn

class QNetwork(nn.Module):
    """
    Q-Network architecture:
    input(5) -> Dense(64, ReLU) -> Dense(64, ReLU) -> output(3, linear Q-values)
    """
    def __init__(self, state_dim=5, action_dim=3):
        super(QNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
        
    def forward(self, x):
        return self.network(x)
