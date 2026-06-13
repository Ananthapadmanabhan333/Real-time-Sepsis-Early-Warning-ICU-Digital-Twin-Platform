import torch
import torch.nn as nn

class DeepSurv(nn.Module):
    """
    Deep Survival Analysis Model (Cox Proportional Hazards Neural Net).
    Predicts the hazard ratio for mortality forecasting.
    """
    def __init__(self, input_dim, hidden_dim=64, num_layers=3, dropout=0.3):
        super(DeepSurv, self).__init__()
        
        layers = []
        in_features = input_dim
        
        for _ in range(num_layers):
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_features = hidden_dim
            
        self.network = nn.Sequential(*layers)
        self.output_layer = nn.Linear(hidden_dim, 1) # Outputs a single risk score (hazard)

    def forward(self, x):
        features = self.network(x)
        risk_score = self.output_layer(features)
        return risk_score

# Note: The loss function for this model would be the Negative Partial Log-Likelihood (Cox PH Loss)
