"""preprocessing_pipeline.pkl: imputação por mediana (aprendida no treino) + ordem das features."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


class FeaturePipeline:
    def __init__(self, features: list[str]):
        self.features = list(features)
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)

    def fit(self, df: pd.DataFrame):
        self.imputer.fit(df[self.features].replace([np.inf, -np.inf], np.nan))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[self.features].replace([np.inf, -np.inf], np.nan)
        return pd.DataFrame(self.imputer.transform(x), columns=self.features, index=df.index)
