"""Model zoo: char n-gram logistic regression, feature-based XGBoost, and a stacked ensemble."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline

from . import config
from .features import features_frame, normalise


def make_char_model() -> Pipeline:
    """TF-IDF over character 3-5-grams of the full URL + logistic regression."""
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300_000),
        LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced"),
    )


def make_feature_model() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.8,
                             tree_method="hist", eval_metric="logloss", random_state=config.RANDOM_STATE, n_jobs=-1)


class URLEnsemble:
    """Stacking: out-of-fold probabilities of both base models -> logistic-regression meta-model."""

    def __init__(self):
        self.char_model = make_char_model()
        self.feat_model = make_feature_model()
        self.meta = LogisticRegression()

    def fit(self, urls: pd.Series, y: np.ndarray, groups: pd.Series, n_splits: int = 5) -> "URLEnsemble":
        urls = urls.map(normalise).reset_index(drop=True)
        y = np.asarray(y)
        X_feat = features_frame(urls)
        oof = np.zeros((len(urls), 2))
        for tr, va in GroupKFold(n_splits=n_splits).split(urls, y, groups):
            cm = make_char_model().fit(urls.iloc[tr], y[tr])
            fm = make_feature_model().fit(X_feat.iloc[tr], y[tr])
            oof[va, 0] = cm.predict_proba(urls.iloc[va])[:, 1]
            oof[va, 1] = fm.predict_proba(X_feat.iloc[va])[:, 1]
        self.oof_ = oof
        self.meta.fit(oof, y)
        self.char_model.fit(urls, y)
        self.feat_model.fit(X_feat, y)
        return self

    def base_probas(self, urls) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        urls = pd.Series(list(urls)).map(normalise)
        X_feat = features_frame(urls)
        return (self.char_model.predict_proba(urls)[:, 1], self.feat_model.predict_proba(X_feat)[:, 1], X_feat)

    def predict_proba(self, urls) -> np.ndarray:
        pc, pf, _ = self.base_probas(urls)
        return self.meta.predict_proba(np.c_[pc, pf])[:, 1]

    def feature_contributions(self, X_feat: pd.DataFrame) -> np.ndarray:
        """SHAP values of the feature model (XGBoost pred_contribs), bias column removed."""
        return self.feat_model.get_booster().predict(xgb.DMatrix(X_feat), pred_contribs=True)[:, :-1]
