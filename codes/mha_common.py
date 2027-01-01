"""Shared code for Notebooks 02-08: item selection, grouped folds, ordinal classifier, scoring rule, metrics.

It lives in one file so that a fitted pipeline saved by one notebook can be loaded by another,
and so that item selection can run inside every training fold.
"""
import contextlib
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import (RFE, SelectorMixin, chi2, f_classif,
                                       mutual_info_classif, mutual_info_regression)
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)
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


class OrdinalClassifier(ClassifierMixin, BaseEstimator):
    """Ordinal classification for Stable < Challenged < Critical (Frank and Hall, 2001).

    Two copies of `estimator` answer "is the status above Stable?" and "is it above Challenged?".
    The three class probabilities are the differences between those two answers.
    """

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array([0, 1, 2])
        self.estimators_ = [clone(self.estimator).fit(X, (y > k).astype(int)) for k in (0, 1)]
        return self

    def predict_proba(self, X):
        above_stable, above_challenged = (m.predict_proba(X)[:, 1] for m in self.estimators_)
        p = np.column_stack([1 - above_stable, above_stable - above_challenged, above_challenged])
        p = np.clip(p, 0, None)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


SCALES = (('PSS', 10, 13, 26), ('GAD', 7, 4, 14), ('PHQ', 9, 4, 14))   # name, items, Stable max, Challenged max


def scoring_rule(X, support):
    """Status from the kept items with no machine learning.

    For each scale: average the kept items, scale up to the full number of items, round, apply the
    standard cut-offs. The status is the median of the three levels.
    X holds all 26 items; support is a True/False mask of the kept ones.
    Returns None when a scale has no kept item, because its level cannot be estimated.
    """
    X, support = np.asarray(X, dtype=float), np.asarray(support, dtype=bool)
    levels = []
    for name, n_items, stable_max, challenged_max in SCALES:
        cols = [i for i, c in enumerate(FEATURE_COLS) if c.startswith(name) and support[i]]
        if not cols:
            return None
        total = np.floor(X[:, cols].mean(axis=1) * n_items + 0.5 + 1e-9)
        levels.append(np.where(total <= stable_max, 0, np.where(total <= challenged_max, 1, 2)))
    return np.sort(np.column_stack(levels), axis=1)[:, 1]


def compute_metrics(y_true, y_pred, y_proba=None):
    """All reported scores. AUC is left out when there are no probabilities (the scoring rule)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = [0, 1, 2]
    f1_cls = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out = {
        'Accuracy'          : accuracy_score(y_true, y_pred),
        'F1_Weighted'       : f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'F1_Macro'          : f1_score(y_true, y_pred, average='macro', zero_division=0),
        'Precision_Macro'   : precision_score(y_true, y_pred, average='macro', zero_division=0),
        'Recall_Macro'      : recall_score(y_true, y_pred, average='macro', zero_division=0),
        'Balanced_Accuracy' : balanced_accuracy_score(y_true, y_pred),
        'MCC'               : matthews_corrcoef(y_true, y_pred),
        'Weighted_Kappa'    : cohen_kappa_score(y_true, y_pred, weights='quadratic'),
        'F1_Stable'         : f1_cls[0], 'F1_Challenged': f1_cls[1], 'F1_Critical': f1_cls[2],
        'Critical_As_Stable': int(((y_true == 2) & (y_pred == 0)).sum()),
    }
    if y_proba is not None:
        out['AUC_Macro_OvR'] = roc_auc_score(y_true, y_proba, multi_class='ovr', average='macro', labels=labels)
    return {k: (v if isinstance(v, int) else round(float(v), 4)) for k, v in out.items()}


def predict_with_stable_threshold(proba, threshold):
    """Say Stable only when P(Stable) reaches the threshold; otherwise the likelier of the other two."""
    proba = np.asarray(proba, dtype=float)
    return np.where(proba[:, 0] >= threshold, 0, 1 + proba[:, 1:].argmax(axis=1))


def choose_stable_threshold(y_true, proba, target_precision=0.90):
    """Smallest threshold (0.50 to 0.99) at which `target_precision` of the Stable calls are right.

    Returns (threshold, reached). If no threshold reaches the target, the one with the highest
    precision is returned and reached is False. Use out-of-fold probabilities only.
    """
    y_true, proba = np.asarray(y_true), np.asarray(proba, dtype=float)
    best_t, best_precision = 0.50, -1.0
    for t in np.round(np.arange(0.50, 0.995, 0.01), 2):
        called = predict_with_stable_threshold(proba, t) == 0
        if not called.any():
            continue
        precision = (y_true[called] == 0).mean()
        if precision >= target_precision:
            return float(t), True
        if precision > best_precision:
            best_t, best_precision = float(t), precision
    return best_t, False