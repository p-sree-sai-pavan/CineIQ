import mlflow
import os
from dotenv import load_dotenv

load_dotenv()

# Configure MLflow
tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
mlflow.set_tracking_uri(tracking_uri)

def start_run(experiment_name="cineiq-training"):
    mlflow.set_experiment(experiment_name)
    return mlflow.start_run()

def log_params(params_dict):
    mlflow.log_params(params_dict)

def log_metrics(metrics_dict):
    mlflow.log_metrics(metrics_dict)

def log_artifact(local_path):
    mlflow.log_artifact(local_path)
