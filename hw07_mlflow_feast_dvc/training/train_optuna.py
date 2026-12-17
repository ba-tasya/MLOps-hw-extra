"""
Скрипт оптимизации гиперпараметров через Optuna с логированием в MLflow.
HW07: Optuna + MLflow Nested Runs.
"""

import os
import tempfile
from pathlib import Path
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
import mlflow
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from pyfunc_model import FraudPyFuncModel


MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "olistguard_fraud_hpo"
HPO_FAST = os.getenv("HPO_FAST") == "1"
N_SPLITS = 2 if HPO_FAST else 3
ITERATIONS = 50 if HPO_FAST else 300

FEATURE_COLS = [
    "total_items_count",
    "total_products_price",
    "total_freight_value",
    "freight_ratio",
    "total_payment_value",
    "max_installments",
    "payment_sequential_count",
    "has_credit_card",
    "has_voucher",
    "has_boleto",
    "order_hour",
    "order_dayofweek",
]


def load_data():
    data_path = Path(__file__).resolve().parents[2] / "common" / "data" / "train_fraud.parquet"
    if data_path.exists():
        df = pd.read_parquet(data_path)
    else:
        np.random.seed(42)
        n = 1500
        df = pd.DataFrame({
            col: np.random.uniform(1, 100, n) for col in FEATURE_COLS
        })
        df["is_fraud"] = np.random.binomial(1, 0.03, n)
    return df


def run_hpo_study(n_trials: int = 5):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data()
    X = df[FEATURE_COLS].copy()
    y = df["is_fraud"].copy()

    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    scale_pos_weight = float(n_neg / max(n_pos, 1))

    with mlflow.start_run(run_name="optuna_study_master") as parent_run:
        mlflow.log_param("n_trials", n_trials)
        mlflow.log_param("scale_pos_weight", scale_pos_weight)

        def objective(trial: optuna.Trial) -> float:
            depth = trial.suggest_int("depth", 4, 8)
            learning_rate = trial.suggest_float("learning_rate", 0.01, 0.2, log=True)
            l2_leaf_reg = trial.suggest_float("l2_leaf_reg", 1.0, 10.0)

            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.log_params({"depth": depth, "learning_rate": learning_rate, "l2_leaf_reg": l2_leaf_reg})
                pr_aucs, roc_aucs = [], []
                folds = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
                for train_idx, val_idx in folds.split(X, y):
                    model = CatBoostClassifier(
                        iterations=ITERATIONS,
                        depth=depth,
                        learning_rate=learning_rate,
                        l2_leaf_reg=l2_leaf_reg,
                        scale_pos_weight=scale_pos_weight,
                        random_seed=42,
                        verbose=False,
                    )
                    model.fit(X.iloc[train_idx], y.iloc[train_idx])
                    proba = model.predict_proba(X.iloc[val_idx])[:, 1]
                    pr_aucs.append(average_precision_score(y.iloc[val_idx], proba))
                    roc_aucs.append(roc_auc_score(y.iloc[val_idx], proba))
                mean_pr_auc = float(np.mean(pr_aucs))
                mlflow.log_metric("val_pr_auc", mean_pr_auc)
                mlflow.log_metric("val_roc_auc", float(np.mean(roc_aucs)))
            return mean_pr_auc

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials)

        print(f"[✓] Лучший Trial: {study.best_trial.number}, PR-AUC: {study.best_value:.4f}")
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_pr_auc", study.best_value)

        # Обучение и логирование финальной модели
        best_model = CatBoostClassifier(
            iterations=ITERATIONS,
            **study.best_params,
            scale_pos_weight=scale_pos_weight,
            verbose=False,
        )
        best_model.fit(X, y)
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "catboost_model.cbm"
            best_model.save_model(str(model_path))
            mlflow.pyfunc.log_model(
                name="model",
                python_model=FraudPyFuncModel(),
                artifacts={"catboost_model": str(model_path)},
                code_paths=[str(Path(__file__).with_name("pyfunc_model.py"))],
                input_example=X.head(5),
            )
        print("[✓] Лучшая модель залогирована в MLflow Artifacts.")
        print(f"[✓] run_id для promote_model.py: {parent_run.info.run_id}")


if __name__ == "__main__":
    run_hpo_study(n_trials=3)