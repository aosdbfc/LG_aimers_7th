"""Shared LightGBM fitting for the fixed and Optuna-tuned configurations."""

import numpy as np
from lightgbm import LGBMRegressor

from forecast.data import HORIZON
from forecast.features import CATEGORICAL, FULL, tabular_features, tabular_training


def fit_lightgbm(train, *, blocks=FULL, iterations=200, objective="tweedie", params=None, seed=42):
    features, target = tabular_training(train, blocks)
    settings = {
        "learning_rate": 0.06, "num_leaves": 31, "min_child_samples": 70,
        "reg_lambda": 1.0, "colsample_bytree": 0.9, "tweedie_variance_power": 1.3,
    }
    settings.update(params or {})
    model = LGBMRegressor(
        objective=objective, n_estimators=iterations, random_state=seed,
        n_jobs=4, verbosity=-1, force_col_wise=True, **settings,
    )
    model.fit(features, target, categorical_feature=CATEGORICAL)
    return model


def predict_lightgbm(model, batch, blocks=FULL):
    prediction = model.predict(tabular_features(batch, blocks)).reshape(-1, HORIZON)
    return np.maximum(prediction, 0)
