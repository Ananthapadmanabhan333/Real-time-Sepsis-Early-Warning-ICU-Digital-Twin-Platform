import mlflow
import os

def setup_mlflow():
    """Initialize MLflow tracking."""
    mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "sepsys_ai_experiment")
    
    # Create experiment if it doesn't exist
    try:
        experiment_id = mlflow.create_experiment(experiment_name)
    except mlflow.exceptions.RestException:
        experiment_id = mlflow.get_experiment_by_name(experiment_name).experiment_id
        
    mlflow.set_experiment(experiment_name)
    return experiment_id

if __name__ == "__main__":
    setup_mlflow()
    print("MLflow tracking initialized.")
