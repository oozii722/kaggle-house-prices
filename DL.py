"""Обучение и прогнозирование цены дома с помощью MLP на PyTorch."""

import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.pipeline import make_pipeline
from torch.utils.data import DataLoader, TensorDataset

from config import Config
from preprocessing import preprocessing_steps


def DL_prepare(version, X_train, y_train):
    """Обучает препроцессор на тренировочных признаках и логарифмах цен."""
    y_train_log = np.log1p(y_train)
    preprocessor = make_pipeline(*preprocessing_steps(version, model_name='dl'))
    X_train_prepared = preprocessor.fit_transform(X_train, y_train_log)
    return X_train_prepared, preprocessor


def get_loaders(X, y=None, batch_size=None, shuffle=False):
    """Создаёт батчи признаков и при наличии цен добавляет их логарифмы."""
    features = torch.as_tensor(np.asarray(X), dtype=torch.float32)

    if y is None:
        dataset = TensorDataset(features)
        default_batch_size = Config.TEST_BATCH_SIZE
    else:
        y_train_log = np.log1p(y)
        labels = torch.as_tensor(np.asarray(y_train_log), dtype=torch.float32)
        dataset = TensorDataset(features, labels)
        default_batch_size = Config.TRAIN_BATCH_SIZE

    if batch_size is None:
        batch_size = default_batch_size
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate(loader, model):
    """Вычисляет RMSE на логарифмах цен по всем объектам в загрузчике."""
    model.eval()
    squared_error = 0.0
    sample_count = 0

    with torch.no_grad():
        for batch in loader:
            features, labels = batch
            predictions = model(features).squeeze(-1)
            squared_error += ((predictions - labels.squeeze(-1)) ** 2).sum().item()
            sample_count += len(labels)

    return (squared_error / sample_count) ** 0.5


def predict(loader, model):
    """Возвращает предсказанные логарифмы цен в порядке строк загрузчика."""
    model.eval()
    predictions = []

    with torch.no_grad():
        for batch in loader:
            (features,) = batch
            predictions.extend(model(features).squeeze(dim=1).cpu().numpy())

    return np.asarray(predictions, dtype=float)


def build_model(input_dim):
    """Создаёт MLP для регрессии по подготовленным признакам."""
    output = nn.Linear(32, 1)
    nn.init.zeros_(output.weight)
    nn.init.constant_(output.bias, 12.0)
    return nn.Sequential(
        nn.Linear(input_dim, 64),
        nn.ReLU(),
        nn.Dropout(p=0.1),
        nn.Linear(64, 32),
        nn.ReLU(),
        output,
    )


def train(
    X_train,
    y_train,
    version="NUM",
    n_epochs=None,
    scheduler_t_max=None,
    *,
    model_factory=None,
    on_epoch_end=None,
):
    """Обучает MLP и возвращает модель с обученным препроцессором.

    Колбэк on_epoch_end получает номер эпохи, модель, препроцессор
    и RMSE по тренировочным батчам текущей эпохи.
    """
    seed = Config.RANDOM_STATE
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if n_epochs is None:
        n_epochs = Config.N_EPOCHS
    if scheduler_t_max is None:
        # При ранней остановке используем тот же график скорости обучения, что и при CV.
        scheduler_t_max = Config.N_EPOCHS
    if model_factory is None:
        model_factory = build_model

    X_train_prepared, preprocessor = DL_prepare(version=version, X_train=X_train, y_train=y_train)
    train_loader = get_loaders(
        X_train_prepared,
        y_train,
        batch_size=Config.TRAIN_BATCH_SIZE,
        shuffle=Config.SHUFFLE,
    )

    model = model_factory(X_train_prepared.shape[1])
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=Config.LR,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=scheduler_t_max,
        eta_min=1e-5,
    )

    for epoch in range(1, n_epochs + 1):
        model.train()
        squared_error = 0.0
        for features, labels in train_loader:
            optimizer.zero_grad()
            predictions = model(features).squeeze(-1)
            loss = loss_fn(predictions, labels)
            loss.backward()
            optimizer.step()
            if on_epoch_end is not None:
                squared_error += loss.item() * len(labels)

        scheduler.step()
        if on_epoch_end is not None:
            train_rmse = (squared_error / len(train_loader.dataset)) ** 0.5
            on_epoch_end(epoch, model, preprocessor, train_rmse)

    return model, preprocessor


def DL_submission(
    model,
    preprocessor,
    X_test,
):
    """Преобразует тестовые признаки и возвращает прогнозы в шкале цен."""

    X_test_prepared = preprocessor.transform(X_test)
    test_loader = get_loaders(X_test_prepared)
    predictions = predict(test_loader, model)
    return np.maximum(np.expm1(predictions), 0)
