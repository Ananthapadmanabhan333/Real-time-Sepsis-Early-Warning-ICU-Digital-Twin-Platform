import torch
import torch.nn as nn

class OrganFailureModel(nn.Module):
    """
    Multi-task model to predict simultaneous organ failures.
    Outputs independent probabilities for: Kidney, Liver, Respiratory, Cardiovascular, Neurological.
    """
    def __init__(self, input_dim, hidden_dim=128):
        super(OrganFailureModel, self).__init__()
        
        self.shared_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        
        # Individual heads for each organ system
        self.kidney_head = self._build_head(hidden_dim)
        self.liver_head = self._build_head(hidden_dim)
        self.respiratory_head = self._build_head(hidden_dim)
        self.cardiovascular_head = self._build_head(hidden_dim)
        self.neuro_head = self._build_head(hidden_dim)
        
    def _build_head(self, hidden_dim):
        return nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        shared_features = self.shared_encoder(x)
        
        return {
            "kidney": self.kidney_head(shared_features).squeeze(),
            "liver": self.liver_head(shared_features).squeeze(),
            "respiratory": self.respiratory_head(shared_features).squeeze(),
            "cardiovascular": self.cardiovascular_head(shared_features).squeeze(),
            "neurological": self.neuro_head(shared_features).squeeze()
        }
