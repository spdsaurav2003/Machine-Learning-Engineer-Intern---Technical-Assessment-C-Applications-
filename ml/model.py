import torch
import torch.nn as nn

class IKNetwork(nn.Module):
    def __init__(self, input_size=3, output_size=3, hidden_sizes=[128, 128, 64]):
        """
        Multi-Layer Perceptron (MLP) for solving Inverse Kinematics.
        Maps Cartesian (x, y, z) to Joint Angles (theta1, theta2, theta3).
        """
        super(IKNetwork, self).__init__()
        
        layers = []
        prev_dim = input_size
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
            
        # Final output regression layer
        layers.append(nn.Linear(prev_dim, output_size))
        
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
