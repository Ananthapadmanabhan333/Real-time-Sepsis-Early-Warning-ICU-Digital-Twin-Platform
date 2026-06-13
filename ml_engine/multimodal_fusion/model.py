import torch
import torch.nn as nn

class MultiModalFusionNetwork(nn.Module):
    def __init__(self, vitals_dim=6, labs_dim=10, notes_dim=768, hidden_dim=128):
        super(MultiModalFusionNetwork, self).__init__()
        
        # Encoders for different modalities
        self.vitals_encoder = nn.Sequential(
            nn.Linear(vitals_dim, 64),
            nn.ReLU()
        )
        
        self.labs_encoder = nn.Sequential(
            nn.Linear(labs_dim, 64),
            nn.ReLU()
        )
        
        self.notes_encoder = nn.Sequential(
            nn.Linear(notes_dim, 128),
            nn.ReLU()
        )
        
        # Fusion layer
        fused_dim = 64 + 64 + 128
        self.fusion_layer = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, vitals, labs, notes):
        v_emb = self.vitals_encoder(vitals)
        l_emb = self.labs_encoder(labs)
        n_emb = self.notes_encoder(notes)
        
        # Concatenate modalities
        fused = torch.cat((v_emb, l_emb, n_emb), dim=-1)
        
        out = self.fusion_layer(fused)
        return out.squeeze()
