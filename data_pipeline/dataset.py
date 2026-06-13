import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

class ICUDataset(Dataset):
    def __init__(self, csv_file, window_size=12, prediction_horizon=6):
        """
        Args:
            csv_file (string): Path to the csv file with mock ICU data.
            window_size (int): Number of hours to look back (e.g., 12 hours).
            prediction_horizon (int): Hours ahead to predict (e.g., predict sepsis 6 hours in advance).
        """
        self.data = pd.read_csv(csv_file)
        self.window_size = window_size
        self.prediction_horizon = prediction_horizon
        
        # Sort by patient and timestamp
        self.data = self.data.sort_values(by=['patient_id', 'timestamp'])
        
        self.features = ['heart_rate', 'respiratory_rate', 'mean_arterial_pressure', 'temperature', 'wbc', 'lactate']
        self.scaler = StandardScaler()
        self.data[self.features] = self.scaler.fit_transform(self.data[self.features])
        
        self.samples = []
        self.labels = []
        
        self._prepare_sequences()
        
    def _prepare_sequences(self):
        grouped = self.data.groupby('patient_id')
        for _, group in grouped:
            group_vals = group[self.features].values
            group_labels = group['sepsis_label'].values
            
            # Need at least window_size + prediction_horizon rows
            if len(group) < self.window_size + self.prediction_horizon:
                continue
                
            for i in range(len(group) - self.window_size - self.prediction_horizon + 1):
                # Window of features
                window = group_vals[i:i + self.window_size]
                
                # We want to predict if sepsis happens 'prediction_horizon' hours after the window
                # e.g. label at i + window_size + prediction_horizon - 1
                target_idx = i + self.window_size + self.prediction_horizon - 1
                label = group_labels[target_idx]
                
                self.samples.append(window)
                self.labels.append(label)
                
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = torch.tensor(self.samples[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y

def get_dataloaders(csv_file, batch_size=32, window_size=12, prediction_horizon=6, train_split=0.8):
    dataset = ICUDataset(csv_file, window_size, prediction_horizon)
    
    train_size = int(train_split * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader
