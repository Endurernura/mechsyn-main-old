"""Regression metrics for validation."""
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)


def pearson_r(y_true, y_pred):
    if np.std(y_pred) < 1e-8 or np.std(y_true) < 1e-8:
        return 0.0
    r, _ = pearsonr(y_true.flatten(), y_pred.flatten())
    return float(r)


def spearman_r(y_true, y_pred):
    r, _ = spearmanr(y_true.flatten(), y_pred.flatten())
    return float(r)


def compute_all_metrics(y_true, y_pred, task_type="regression"):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    return dict(rmse=rmse(y_true, y_pred), mae=mae(y_true, y_pred),
                r2=r2_score(y_true, y_pred), pearson=pearson_r(y_true, y_pred),
                spearman=spearman_r(y_true, y_pred))
