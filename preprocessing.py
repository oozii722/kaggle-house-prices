"""Подготовка числовых и категориальных признаков для моделей House Prices."""

from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
import pandas as pd

from config import Config

#NUM; OHE; OHE + OE; OHE + TE; OHE + OE + TE;


def create_ohe(X, cols, ohe, ft=False):
    """One-hot Encoding."""
    if ft:
        encoded_array = ohe.fit_transform(X[cols])
    else:
        encoded_array = ohe.transform(X[cols])

    encoded_cols = ohe.get_feature_names_out(cols)

    encoded_df = pd.DataFrame(encoded_array,columns=encoded_cols,index=X.index)
            
    X = X.drop(columns=cols)
    X = pd.concat([X, encoded_df], axis=1)

    return X


def create_oe(X,cols,oe_dict):
    """Ordinal Encoding."""
    X[cols] = X[cols].fillna('NA')

    for col in cols:
        X[col] = X[col].map(oe_dict)
    
    return X


def create_te(X,cols,te,y=None,ft=False):
    """Target encoding."""
    if ft:
        t_encoded_array = te.fit_transform(X[cols], y)
    else:
        t_encoded_array = te.transform(X[cols])

    t_encoded_cols = te.get_feature_names_out(cols)
    t_encoded_df = pd.DataFrame(t_encoded_array,columns=t_encoded_cols,index=X.index)

    X = X.drop(columns=cols)
    X = pd.concat([X, t_encoded_df], axis=1)

    return X


class FeatureEngineer(BaseEstimator,TransformerMixin):
    """Добавляет производные признаки и кодирует категории по схеме эксперимента."""


    def __init__(self,version):
        """Настраивает схему признаков и кодировщики категорий."""
        self.version = version
        self.cat_cols = Config.CAT_COLS
        self.ohe_cols = Config.CAT_COLS
        self.oe_cols = Config.OE_COLS
        self.te_cols = Config.TE_COLS
        self.oe_dict = {'NA': 0,
            'Po': 1,
            'Fa': 2,
            'TA': 3,
            'Gd': 4,
            'Ex': 5
            }
        self.flag = Config.FLAG

        self.ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        target_cv = KFold(
            n_splits=Config.CV_SPLITS,
            shuffle=Config.SHUFFLE,
            random_state=Config.RANDOM_STATE if Config.SHUFFLE else None,
        )
        self.TargetE = TargetEncoder(target_type='continuous', cv=target_cv)


    def fit(self, X, y=None):
        """Обучает кодировщики для последующего преобразования новых данных."""
        if self.version in {"OHE"}:
            self.ohe.fit(X[self.ohe_cols])

        if self.version in {'OHE + OE'}:
            self.ohe_cols_ = [col for col in self.cat_cols if col not in self.oe_cols]

            self.ohe.fit(X[self.ohe_cols_])

        if self.version in {'OHE + TE'}:
            self.ohe_cols_ = [col for col in self.cat_cols if col not in self.te_cols]

            self.TargetE.fit(X[self.te_cols],y)
            self.ohe.fit(X[self.ohe_cols_])

        if self.version in {'OHE + OE + TE'}:
            self.ohe_cols_ = [col for col in self.cat_cols if col not in self.oe_cols and col not in self.te_cols]

            self.TargetE.fit(X[self.te_cols],y)
            self.ohe.fit(X[self.ohe_cols_])
            
        return self


    def fit_transform(self, X, y=None):
        X = X.copy()

        if self.version in {'OHE + TE'}:
            self.ohe_cols_ = [col for col in self.cat_cols if col not in self.te_cols]

            if self.flag:
                X['TotalSF'] = X['TotalBsmtSF'] + X['GrLivArea']
                X['Count_of_baths'] = X['FullBath'] + X['HalfBath']*0.5 + X['BsmtFullBath'] + X['BsmtHalfBath']*0.5 

            X = create_te(X,self.te_cols,self.TargetE,y,ft=True)
            X = create_ohe(X,self.ohe_cols_,self.ohe,ft=True)

        elif self.version in {'OHE + OE + TE'}:
            self.ohe_cols_ = [col for col in self.cat_cols if col not in self.oe_cols and col not in self.te_cols]

            if self.flag:
                X['TotalSF'] = X['TotalBsmtSF'] + X['GrLivArea']
                X['Count_of_baths'] = X['FullBath'] + X['HalfBath']*0.5 + X['BsmtFullBath'] + X['BsmtHalfBath']*0.5 

            X = create_oe(X,self.oe_cols,self.oe_dict)
            X = create_te(X,self.te_cols,self.TargetE,y,ft=True)
            X = create_ohe(X,self.ohe_cols_,self.ohe,ft=True)            

        else: return super().fit_transform(X, y)

        return X


    def transform(self,X):
        """Преобразует новые строки уже обученными кодировщиками."""
        X = X.copy()

        if self.flag:
            X['TotalSF'] = X['TotalBsmtSF'] + X['GrLivArea']
            X['Count_of_baths'] = X['FullBath'] + X['HalfBath']*0.5 + X['BsmtFullBath'] + X['BsmtHalfBath']*0.5 

        if self.version in {"OHE"}:
            X = create_ohe(X,self.cat_cols,self.ohe)

        if self.version in {'NUM'}:
            X = X.drop(columns=self.cat_cols)

        if self.version in {'OHE + OE'}:
            X = create_oe(X,self.oe_cols,self.oe_dict)
            X = create_ohe(X,self.ohe_cols_,self.ohe)
        
        if self.version in {'OHE + TE'}:
            X = create_te(X,self.te_cols,self.TargetE)
            X = create_ohe(X,self.ohe_cols_,self.ohe)

        if self.version in {'OHE + OE + TE'}:

            X = create_oe(X,self.oe_cols,self.oe_dict)
            X = create_te(X,self.te_cols,self.TargetE)
            X = create_ohe(X,self.ohe_cols_,self.ohe)            

        return X

def preprocessing_steps(version, model_name):
    """Собирает преобразование признаков, заполнение пропусков и масштабирование."""
    steps = [FeatureEngineer(version=version), SimpleImputer(strategy='median')]

    if Config.MODEL_SCALING.get(model_name, False):
        steps.append(StandardScaler())
    
    return steps
