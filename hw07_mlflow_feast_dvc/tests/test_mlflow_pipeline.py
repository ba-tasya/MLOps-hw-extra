"""
Тесты для проверки Feast Feature Store и пайплайна MLflow.
HW07: Feast and MLflow Tests.
"""

from pathlib import Path
import os

import numpy as np
import pandas as pd
import pytest
import yaml


def test_feast_config_exists():
    """Проверка конфигурации Feast feature_store.yaml."""
    cfg_path = Path("feature_store/feature_store.yaml")
    assert cfg_path.exists()
    content = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert content["project"] == "olistguard_features"
    assert "online_store" in content
    assert content["online_store"]["type"] == "redis"
    assert content.get("offline_store", {}).get("type") == "file"


def test_dvc_pipeline_file():
    """Проверка манифеста DVC pipeline."""
    dvc_file = Path("dvc_pipeline/dvc.yaml")
    assert dvc_file.exists()
    content = yaml.safe_load(dvc_file.read_text(encoding="utf-8"))
    assert "stages" in content
    assert "preprocess" in content["stages"]


def test_hpo_nested_mlflow_run(tmp_path, monkeypatch):
    """Один Optuna trial пишет nested MLflow run с метрикой val_pr_auc."""
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("HPO_FAST", "1")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")

    import train_optuna as train_mod

    def _tiny_data():
        rng = np.random.default_rng(42)
        n = 400
        df = pd.DataFrame({col: rng.uniform(1, 100, n) for col in train_mod.FEATURE_COLS})
        # Чуть более отделимый сигнал, чем чистый шум
        score = (
            0.02 * df["total_payment_value"]
            + 0.3 * df["max_installments"]
            + rng.normal(0, 1, n)
        )
        df["is_fraud"] = (score > np.quantile(score, 0.92)).astype(int)
        if df["is_fraud"].sum() < 5:
            df.loc[df.index[:10], "is_fraud"] = 1
        return df

    monkeypatch.setattr(train_mod, "load_data", _tiny_data)
    train_mod.MLFLOW_TRACKING_URI = tracking_uri
    train_mod.run_hpo_study(n_trials=1)

    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(train_mod.EXPERIMENT_NAME)
    assert exp is not None
    runs = client.search_runs([exp.experiment_id], max_results=20)
    assert len(runs) >= 2, "Ожидались parent + nested child runs"

    child_with_metric = [
        r
        for r in runs
        if r.data.metrics.get("val_pr_auc") is not None
        and r.info.run_name
        and r.info.run_name.startswith("trial_")
    ]
    assert child_with_metric, "Нет nested trial-run с метрикой val_pr_auc"
    assert child_with_metric[0].data.metrics["val_pr_auc"] > 0.0


def test_pyfunc_predict_uses_model(tmp_path):
    """Custom PyFunc должен возвращать predict_proba модели, а не нули."""
    from catboost import CatBoostClassifier
    from pyfunc_model import FraudPyFuncModel

    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "f1": rng.normal(size=120),
            "f2": rng.normal(size=120),
        }
    )
    y = (X["f1"] + X["f2"] > 0).astype(int)
    model = CatBoostClassifier(iterations=30, depth=3, verbose=False)
    model.fit(X, y)
    model_path = tmp_path / "m.cbm"
    model.save_model(str(model_path))

    wrapper = FraudPyFuncModel()
    context = type("Ctx", (), {"artifacts": {"catboost_model": str(model_path)}})()
    wrapper.load_context(context)
    preds = wrapper.predict(context, X.head(10))
    assert len(preds) == 10
    assert not np.allclose(preds, 0.0), "PyFunc вернул нули — реализуйте predict_proba"
    expected = model.predict_proba(X.head(10))[:, 1]
    np.testing.assert_allclose(preds, expected, rtol=1e-5)
