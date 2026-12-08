# House Prices

Прогнозирование цены продажи дома (`SalePrice`) с помощью классических регрессоров, ансамблей и полносвязной нейросети на PyTorch. [Соревнование Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

## Результаты

CV — средний RMSE на шкале `log1p(SalePrice)` по валидационным фолдам. LB — оценка отправки на публичном лидерборде Kaggle. Для обеих оценок меньшее значение лучше.

<details>
<summary>Таблица результатов</summary>

| Model | Exp + Flag | CV | LB |
|---|---|---:|---:|
| CatBoost RSCV | OHE + OE + TE · `False` | 0.11130 | 0.12729 |
| CatBoost Baseline with outliers | OHE · `False` | 0.12360 | 0.12574 |
| CatBoost RSCV | OHE + OE + TE · `True` | 0.11070 | 0.12686 |
| Ridge RSCV | OHE + OE + TE · `False` | 0.11751 | 0.16704 |
| Forest RSCV | OHE + OE + TE · `True` | 0.12898 | 0.14289 |
| KNN RSCV | NUM · `True` | 0.14988 | 0.16326 |
| XGBoost RSCV | OHE + OE + TE · `True` | 0.11330 | 0.13222 |
| DNN | OHE + OE + TE · `True` | 0.12080 | 0.14380 |
| Voting (CatBoost, Ridge, XGBoost) | OHE + OE + TE · `True` | 0.10935 | 0.12693 |
| StackRidge (CatBoost, Ridge, XGBoost) | OHE + OE + TE · `True` | **0.10913** | 0.12604 |
| CatBoost RSCV with outliers | OHE + OE + TE · `True` | 0.12300 | 0.12275 |
| DNN with outliers | OHE + OE + TE · `True` | 0.14650 | 0.14186 |
| StackRidge (CatBoost, Ridge, XGBoost) with outliers | OHE + OE + TE · `True` | 0.12450 | **0.12232** |
| Voting (CatBoost, Ridge, XGBoost) with outliers | OHE + OE + TE · `True` | 0.12350 | 0.12516 |
| Ridge RSCV with outliers | OHE + OE + TE · `True` | 0.14140 | 0.14318 |

</details>

## Эксперименты с признаками

- `NUM` — числовые признаки.
- `OHE` — one-hot-кодирование категориальных признаков.
- `OHE + OE` — порядковое кодирование оценок качества и состояния, например `ExterQual` и `KitchenQual`. Для остальных категорий используется OHE.
- `OHE + TE` — целевое кодирование `Neighborhood`, `Exterior1st` и `Exterior2nd`. Для остальных категорий используется OHE.
- `OHE + OE + TE` — сочетание всех трёх способов кодирования.

При `FLAG = True` добавляются суммарная площадь подвала и жилой зоны (`TotalSF`) и число ванных комнат с весом 0.5 для неполных (`Count_of_baths`). Предобработка обучается внутри каждого фолда. После построения признаков оставшиеся пропуски заполняются медианой. Масштабирование зависит от модели. [Код предобработки](preprocessing.py)

## Локальный запуск

В корне репозитория создайте окружение Conda с Python 3.11.

```bash
conda env create -f environment.yml
```

Скачайте `train.csv` и `test.csv` и положите их в каталог `data/` в корне проекта. [Данные Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)

```bash
conda run --no-capture-output -n hprices python main.py
```

Скрипт оценивает выбранную конфигурацию на пяти фолдах и затем обучает модель на всех размеченных данных. В режиме `DL` число эпох выбирается по минимуму средней ошибки на валидации.

<details>
<summary>Настройки запуска</summary>

Параметры находятся в [config.py](config.py).

- `MODE` — `DL` для MLP (по умолчанию) или `ML` для классических моделей.
- `MODEL_NAME` — `ridge`, `linreg`, `knn`, `tree`, `forest`, `cat` (по умолчанию в режиме `ML`) или `xg`.
- `USE_ENSEMBLE` включает ансамбль в режиме `ML`. Его состав задаёт `ENSEMBLE_MODELS`, а `ENSEMBLE_TYPE` выбирает `voting` или `stack_ridge`.
- `EXPERIMENT` — схема признаков для `main.py`. По умолчанию это `OHE + OE + TE`. Список `EXPERIMENTS` используется для сравнений в ноутбуках.
- `FLAG` включает производные признаки. По умолчанию включён.
- `CV_SPLITS`, `SHUFFLE`, `RANDOM_STATE` — число фолдов, перемешивание и сид. По умолчанию `5`, `True` и `888`.
- `N_EPOCHS`, `LR` — максимальное число эпох MLP при кросс-валидации и начальная скорость обучения. По умолчанию `60` и `3e-4`.
- `TRAIN_BATCH_SIZE`, `TEST_BATCH_SIZE` — размеры батчей. По умолчанию `64` и `256`.
- `MODEL_SCALING` задаёт масштабирование. По умолчанию оно включено для Ridge, линейной регрессии, KNN и MLP.

</details>

## Выходные файлы

Скрипт печатает CV RMSLE в консоли и сохраняет CSV со столбцами `Id` и `SalePrice`. В режиме `ML` файл называется `submission/submission_<модель_или_ансамбль>.csv`, в режиме `DL` — `submission/submission_dl.csv`.

## Ноутбуки

- [EDA](notebooks/eda/prices.ipynb)
- [Эксперименты ML](notebooks/experiments/prices_ML.ipynb)
- [Эксперименты DL](notebooks/experiments/prices_DL.ipynb)

Описания ноутбуков и место для выводов есть в [журнале экспериментов](EXPERIMENTS.md).

Для запуска JupyterLab из PowerShell перейдите в корень проекта. Переменная `PYTHONPATH` позволяет ноутбукам во вложенных папках импортировать модули проекта.

```powershell
$env:PYTHONPATH = (Get-Location).Path
conda run --no-capture-output -n hprices python -m jupyterlab
```
