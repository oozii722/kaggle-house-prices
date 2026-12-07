"""Запускает выбранную модель, печатает оценку CV и сохраняет сабмит."""

import numpy as np
import pandas as pd

import ML
from config import Config
from submissions import save_submission


def run_ml(X_train, y_train, X_test, version):
    """Оценивает ML-модель по фолдам и обучает её на всех данных для сабмита."""
    if Config.USE_ENSEMBLE:
        model_name = Config.ENSEMBLE_TYPE
        model = ML.build_regression_ensemble(model_name, version, Config.ENSEMBLE_MODELS)
        print(f"ML | {version} | {model_name}: {', '.join(Config.ENSEMBLE_MODELS)}")
    else:
        model_name = Config.MODEL_NAME
        model = ML.build_pipeline(version, model_name)
        print(f"ML | {version} | {model_name}")

    y_log = np.log1p(y_train)
    train_score, val_score = ML.RMSLE_CV_prediction(X_train, y_log, model)
    print(f"CV RMSLE | train: {train_score:.4f} | validation: {val_score:.4f}")

    model.fit(X_train, y_log)
    prices = np.maximum(np.expm1(model.predict(X_test)), 0)
    return prices, f"submission_{model_name}.csv"


def run_dl(X_train, y_train, X_test, version):
    """Выбирает число эпох по CV и обучает MLP для прогноза на тесте."""
    import DL

    def score_fold(train_idx, val_idx):
        """Собирает ошибки валидации по эпохам одного фолда."""
        X_val, y_val = X_train.iloc[val_idx], y_train[val_idx]
        val_loader = None
        scores = []

        def score_epoch(_epoch, model, preprocessor, _train_rmse):
            """Преобразует валидацию один раз и переиспользует её в каждой эпохе."""
            nonlocal val_loader
            if val_loader is None:
                val_loader = DL.get_loaders(
                    preprocessor.transform(X_val), y_val, batch_size=Config.TEST_BATCH_SIZE
                )
            scores.append(DL.evaluate(val_loader, model))

        DL.train(
            X_train.iloc[train_idx],
            y_train[train_idx],
            version=version,
            on_epoch_end=score_epoch,
        )
        return scores

    print(f"DL | {version} | MLP")
    fold_scores = []
    for fold, (train_idx, val_idx) in enumerate(ML.get_cv().split(X_train), start=1):
        scores = score_fold(train_idx, val_idx)
        fold_scores.append(scores)
        print(f"Fold {fold} | final epoch RMSLE: {scores[-1]:.4f}")

    mean_scores = np.mean(fold_scores, axis=0)
    best_index = mean_scores.argmin()
    best_epoch = int(best_index) + 1
    print(f"CV RMSLE: {mean_scores[best_index]:.4f} | epoch: {best_epoch}")

    model, preprocessor = DL.train(
        X_train,
        y_train,
        version=version,
        n_epochs=best_epoch,
    )
    return DL.DL_submission(model, preprocessor, X_test), "submission_dl.csv"


def main():
    """Читает данные, запускает эксперимент из Config и сохраняет прогнозы."""
    run = {"ML": run_ml, "DL": run_dl}[Config.MODE]

    train = pd.read_csv(Config.TRAIN_PATH)
    test = pd.read_csv(Config.TEST_PATH)

    X_train = train.drop(columns=[Config.ID_COLUMN, Config.TARGET_COLUMN])
    y_train = train[Config.TARGET_COLUMN].to_numpy(copy=True)
    X_test = test.drop(columns=Config.ID_COLUMN)

    prices, filename = run(X_train, y_train, X_test, Config.EXPERIMENT)
    save_submission(test[Config.ID_COLUMN], prices, filename)
    print(f"Submission saved: {Config.PROJECT_ROOT / 'submission' / filename}")


if __name__ == "__main__":
    main()
