"""
Скрипт регистрации модели в MLflow Model Registry и присвоения алиаса Champion.
HW07: Model Registry Promotion.
"""

import os
import mlflow
from mlflow.tracking import MlflowClient

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
REGISTERED_MODEL_NAME = "OlistGuard_FraudClassifier"


def promote_to_champion(run_id: str):
    """
    Регистрирует модель из запуска run_id и назначает алиас Champion.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    model_uri = f"runs:/{run_id}/model"
    print(f"[*] Регистрация модели из {model_uri} в Model Registry...")

    version = mlflow.register_model(model_uri, REGISTERED_MODEL_NAME)
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "Champion", version.version)
    print(f"[✓] {REGISTERED_MODEL_NAME} v{version.version} -> alias Champion")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        promote_to_champion(sys.argv[1])
    else:
        print("Использование: uv run python promote_model.py <RUN_ID>")
