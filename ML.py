"""Пайплайны, ансамбли и кросс-валидация регрессионных моделей."""

import numpy as np
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor, StackingRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from config import Config
from preprocessing import preprocessing_steps


def get_model(model_name=None):
    """Создаёт регрессор с заданными в Config параметрами."""
    if model_name is None:
        model_name = Config.MODEL_NAME

    model_specs = {
        "ridge": (Ridge, Config.RIDGE_PARAMS),
        "linreg": (LinearRegression, Config.LINREG_PARAMS),
        "knn": (KNeighborsRegressor, Config.KNN_PARAMS),
        "tree": (DecisionTreeRegressor, Config.TREE_PARAMS),
        "forest": (RandomForestRegressor, Config.FOREST_PARAMS),
        "cat": (CatBoostRegressor, Config.CAT_PARAMS),
        "xg": (XGBRegressor, Config.XG_PARAMS),
    }
    model_class, parameters = model_specs[model_name]
    return model_class(**parameters)


def build_pipeline(version, model_name=None):
    """Собирает препроцессинг и выбранный регрессор в один пайплайн."""
    if model_name is None:
        model_name = Config.MODEL_NAME
    steps = preprocessing_steps(version, model_name)
    return make_pipeline(*steps, get_model(model_name))


def build_regression_ensemble(name, version, base_model_names):
    """Собирает Voting или стекинг с Ridge из независимых пайплайнов."""
    estimators = [
        (model_name, build_pipeline(version, model_name))
        for model_name in base_model_names
    ]
    if name == "voting":
        return VotingRegressor(estimators=estimators)
    if name == "stack_ridge":
        return StackingRegressor(
            estimators=estimators,
            final_estimator=Ridge(),
            cv=Config.CV_SPLITS,
        )
    raise ValueError(f"Unknown ensemble: {name!r}")


build_ensemble = build_regression_ensemble


def train_model(X_train, y_train, pipeline):
    """Обучает пайплайн и возвращает его."""
    return pipeline.fit(X_train, y_train)


def RMSLE_CV_prediction(X, y, pipeline):
    """Возвращает средний RMSE по фолдам на обучении и валидации.

    Для расчёта RMSLE передайте y в шкале log1p.
    """
    scores = cross_validate(
        pipeline, X=X, y=y, cv=get_cv(),
        scoring="neg_root_mean_squared_error", return_train_score=True,
    )
    return float(-scores["train_score"].mean()), float(-scores["test_score"].mean())


def exp_scores(X, y, experiments, model_name=None):
    """Печатает оценки CV для каждой схемы признаков."""
    for experiment in experiments:
        pipeline = build_pipeline(experiment, model_name)
        print(f"{experiment}: {RMSLE_CV_prediction(X, y, pipeline)}")


def get_cv():
    """Создаёт разбиение для внешней кросс-валидации."""
    return KFold(
        n_splits=Config.CV_SPLITS,
        shuffle=Config.SHUFFLE,
        random_state=Config.RANDOM_STATE if Config.SHUFFLE else None,
    )


def submission_score(X_train, y_train, X_test, version, model_name=None, log_target=False):
    """Обучает модель и возвращает прогнозы в исходной шкале цен."""
    target = np.log1p(y_train) if log_target else y_train
    pipeline = build_pipeline(version, model_name)
    predictions = train_model(X_train, target, pipeline).predict(X_test)
    if log_target:
        predictions = np.maximum(np.expm1(predictions), 0)
    return predictions
