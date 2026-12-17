"""
Кастомная обертка Custom PyFunc для скоринга антифрода.
HW07: Custom PyFunc.

Вход — DataFrame с признаками модели. Online-обогащение через Feast
делает serving-клиент (`get_online_features`), затем вызывает predict.
"""

from typing import Any
import mlflow.pyfunc
import numpy as np
import pandas as pd


class FraudPyFuncModel(mlflow.pyfunc.PythonModel):
    """Custom PyFunc: загружает CatBoost и возвращает P(fraud)."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext):
        import catboost
        self.model = catboost.CatBoostClassifier()
        self.model.load_model(context.artifacts["catboost_model"])

    def predict(self, context: mlflow.pyfunc.PythonModelContext, model_input: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(model_input)[:, 1]
