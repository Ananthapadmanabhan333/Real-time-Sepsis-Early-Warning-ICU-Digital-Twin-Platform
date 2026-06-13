import os
import sys
import pytorch_lightning as pl
from pytorch_lightning.loggers import MLFlowLogger

# Add parent dir to path so we can import other modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data_pipeline.dataset import get_dataloaders
from ml_engine.temporal_transformer.model import SepsisTemporalTransformer
from ml_engine.training.lightning_module import SepsisLightningModule

def main():
    # Setup data
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data_pipeline", "mock_icu_data.csv")
    
    if not os.path.exists(data_path):
        print(f"Data not found at {data_path}. Please run data_pipeline/ingest_mock.py first.")
        return
        
    train_loader, val_loader = get_dataloaders(data_path, batch_size=32)
    
    # Setup model
    input_dim = 6 # number of features from mock data
    model = SepsisTemporalTransformer(input_dim=input_dim)
    lit_model = SepsisLightningModule(model)
    
    # Setup MLflow Logger
    mlf_logger = MLFlowLogger(experiment_name="sepsys_ai_transformer", tracking_uri="sqlite:///mlflow.db")
    
    # Setup Trainer
    trainer = pl.Trainer(
        max_epochs=5,
        logger=mlf_logger,
        log_every_n_steps=5
    )
    
    print("Starting training of Temporal Transformer...")
    trainer.fit(lit_model, train_loader, val_loader)
    print("Training complete!")

if __name__ == "__main__":
    main()
