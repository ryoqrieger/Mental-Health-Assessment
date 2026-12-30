"""Shared code for Notebooks 02-08: the eight item-selection methods and the grouped folds.

It lives in one file so that a fitted pipeline saved by one notebook can be loaded by another,
and so that item selection can run inside every training fold.
"""
import contextlib
import warnings

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import (RFE, SelectorMixin, chi2, f_classif,
                                       mutual_info_classif, mutual_info_regression)
from sklearn.model_selection import StratifiedGroupKFold

SEED       = 42
N_FEATURES = 15
METHODS    = ['rfe', 'skb', 'fscs', 'etc', 'pc', 'mi', 'mir', 'vt']
FEATURE_COLS = ([f'PSS{i}' for i in range(1, 11)] +
                [f'GAD{i}' for i in range(1, 8)] +
                [f'PHQ{i}' for i in range(1, 10)])


@contextlib.contextmanager
def quiet():
    """Local warning filter, active only inside the `with` block. Nothing is silenced globally."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield


def score_items(method, X, y, n_features=N_FEATURES):
    """Relevance score of every column of X (higher = more relevant)."""
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    with quiet():
        if method == 'rfe':
            sel = RFE(RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
                      n_features_to_select=n_features).fit(X, y)
            scores = (sel.ranking_.max() - sel.ranking_ + 1).astype(float)
        elif method == 'skb':
            scores = f_classif(X, y)[0]
        elif method == 'fscs':
            scores = chi2(X, y)[0]
        elif method == 'etc':
            scores = ExtraTreesClassifier(n_estimators=100, random_state=SEED,
                                          n_jobs=1).fit(X, y).feature_importances_
        elif method == 'pc':
            scores = [abs(np.corrcoef(X[:, i], y.astype(float))[0, 1]) for i in range(X.shape[1])]
        elif method == 'mi':
            scores = mutual_info_classif(X, y, random_state=SEED)
        elif method == 'mir':
            scores = mutual_info_regression(X, y.astype(float), random_state=SEED)
        elif method == 'vt':
            scores = X.var(axis=0)
        else:
            raise ValueError(f'unknown method: {method}')
    return np.nan_to_num(np.asarray(scores, dtype=float))


def rank_items(method, X, y, n_features=N_FEATURES):
    """(scores, order): order lists column positions from best to worst, ties by position."""
    scores = score_items(method, X, y, n_features)
    return scores, np.argsort(-scores, kind='stable')


class ItemSelector(SelectorMixin, BaseEstimator):
    """Pipeline step that keeps the best `n_features` columns, chosen from the data it is fitted on.

    Use it as SMOTE -> ItemSelector -> StandardScaler -> model, so that every training fold
    chooses its own items and the validation students play no part in the choice.
    """

    def __init__(self, method='rfe', n_features=N_FEATURES):
        self.method = method
        self.n_features = n_features

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        _, order = rank_items(self.method, X, y, self.n_features)
        self.n_features_in_ = X.shape[1]
        self.support_ = np.zeros(X.shape[1], dtype=bool)
        self.support_[order[:self.n_features]] = True
        return self

    def _get_support_mask(self):
        return self.support_


def grouped_folds(y, groups, n_splits=5, seed=SEED):
    """Stratified folds in which students with identical answers always stay on the same side."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))