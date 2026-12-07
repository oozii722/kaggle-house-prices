"""Настройки запуска моделей и экспериментов House Prices."""

from pathlib import Path


class Config:
    """Хранит пути к данным, настройки CV и параметры моделей."""

    PROJECT_ROOT = Path(__file__).resolve().parent
    DATA_DIR = PROJECT_ROOT / "data"
    TRAIN_PATH = DATA_DIR / "train.csv"
    TEST_PATH = DATA_DIR / "test.csv"
    ID_COLUMN = 'Id'
    TARGET_COLUMN = 'SalePrice'
    CAT_COLS = [
        'MSZoning',
        'Street',
        'Alley',
        'LotShape',
        'LandContour',
        'Utilities',
        'LotConfig',
        'LandSlope',
        'Neighborhood',
        'Condition1',
        'Condition2',
        'BldgType',
        'HouseStyle',
        'RoofStyle',
        'RoofMatl',
        'Exterior1st',
        'Exterior2nd',
        'MasVnrType',
        'ExterQual',
        'ExterCond',
        'Foundation',
        'BsmtQual',
        'BsmtCond',
        'BsmtExposure',
        'BsmtFinType1',
        'BsmtFinType2',
        'Heating',
        'HeatingQC',
        'CentralAir',
        'Electrical',
        'KitchenQual',
        'Functional',
        'FireplaceQu',
        'GarageType',
        'GarageFinish',
        'GarageQual',
        'GarageCond',
        'PavedDrive',
        'PoolQC',
        'Fence',
        'MiscFeature',
        'SaleType',
        'SaleCondition',
    ]
    OE_COLS = [
        'ExterQual',
        'ExterCond',
        'BsmtQual',
        'BsmtCond',
        'HeatingQC',
        'KitchenQual',
        'FireplaceQu',
        'GarageQual',
        'GarageCond',
        'PoolQC',
    ]
    TE_COLS = [
        'Neighborhood',
        'Exterior1st',
        'Exterior2nd',
    ]

    # Настройки эксперимента.
    RANDOM_STATE = 888
    SHUFFLE = True
    CV_SPLITS = 5
    MODE = "DL"  # "ML" or "DL"
    USE_ENSEMBLE = False  # ML only
    ENSEMBLE_MODELS = ["cat", "ridge", "xg"]
    ENSEMBLE_TYPE = "voting"  # "voting" or "stack_ridge"
    EXPERIMENT = "OHE + OE + TE"
    EXPERIMENTS = ['NUM', 'OHE', 'OHE + OE', 'OHE + TE', 'OHE + OE + TE']
    FLAG = True

    # Обучение MLP.
    TRAIN_BATCH_SIZE = 64
    TEST_BATCH_SIZE = 256
    N_EPOCHS = 60
    LR = 3e-4

    # Регрессионные модели.
    MODEL_NAME = "cat"

    MODEL_SCALING = {
        'ridge': True,
        'linreg': True,
        "knn": True,
        "tree": False,
        "forest": False,
        "cat": False,
        "xg": False,
        'dl': True,
    }

    RIDGE_PARAMS = {'solver': 'lsqr', 'alpha': 208.09}

    LINREG_PARAMS = {}

    KNN_PARAMS = {
        'weights': 'distance',
        'p': 1,
        'n_neighbors': 7,
    }

    TREE_PARAMS = {}

    FOREST_PARAMS = {
        'random_state': RANDOM_STATE,
        'n_estimators': 1000,
        'min_samples_split': 6,
        'min_samples_leaf': 2,
        'max_samples': 0.8,
        'max_features': 0.4,
        'max_depth': 12,
        'bootstrap': True,
    }

    CAT_PARAMS = {
        'random_state': RANDOM_STATE,
        'verbose': False,
        'subsample': 0.75,
        'rsm': 0.9,
        'random_strength': 8,
        'n_estimators': 2000,
        'max_depth': 4,
        'learning_rate': 0.03,
        'l2_leaf_reg': 12,
        'bootstrap_type': 'Bernoulli',
    }

    XG_PARAMS = {
        'random_state': RANDOM_STATE,
        'subsample': 0.9,
        'reg_lambda': 3,
        'reg_alpha': 0.3,
        'n_estimators': 1250,
        'min_child_weight': 5,
        'max_depth': 2,
        'learning_rate': 0.02,
        'colsample_bytree': 0.15,
    }
