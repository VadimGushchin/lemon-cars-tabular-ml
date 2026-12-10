"""Метрики бинарной классификации (ручные NumPy-реализации и функции оценки моделей)."""

import numpy as np
from sklearn.metrics import precision_score, recall_score, roc_auc_score


def gini_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Вычисляет коэффициент Джини (2 * ROC-AUC - 1).
    Вход: бинарные метки y_true (N,) и вероятности y_score (N,). Выход: float в диапазоне [-1, 1].
    """
    return float(2 * roc_auc_score(y_true, y_score) - 1)


def evaluate_single_split(
    model: object, X: np.ndarray, y: np.ndarray, model_name: str = ""
) -> dict[str, object]:
    """Оценивает модель на одной выборке по Precision, Recall и Gini.
    Вход: обученная model, матрица X, метки y, имя model_name. Выход: словарь с округлёнными метриками.
    """
    predicted_labels = model.predict(X)
    predicted_scores = model.predict_proba(X)[:, 1]
    return {
        "Model": model_name,
        "Precision": round(float(precision_score(y, predicted_labels)), 4),
        "Recall": round(float(recall_score(y, predicted_labels)), 4),
        "Gini": round(gini_score(y, predicted_scores), 4),
    }


def evaluate_splits(
    model: object,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    """Оценивает модель одновременно на train, validation и test по Gini.
    Вход: model и 3 пары (X, y). Выход: словарь {'train_gini', 'val_gini', 'test_gini'}.
    """
    split_pairs = (
        ("train_gini", X_train, y_train),
        ("val_gini", X_val, y_val),
        ("test_gini", X_test, y_test),
    )
    return {
        metric_key: gini_score(targets, model.predict_proba(features)[:, 1])
        for metric_key, features, targets in split_pairs
    }


def roc_auc_manual(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Вычисляет ROC-AUC вручную методом суммы рангов (Mann-Whitney U).
    Вход: бинарные метки y_true (N,) и скоры y_score (N,). Выход: ROC-AUC или np.nan при одном классе.
    """
    targets = np.asarray(y_true)
    scores = np.asarray(y_score)
    positive_count = int(np.sum(targets == 1))
    negative_count = len(targets) - positive_count
    if positive_count == 0 or negative_count == 0:
        return float(np.nan)

    sorted_targets = targets[np.argsort(scores)]
    positive_ranks = np.where(sorted_targets == 1)[0] + 1
    rank_sum = float(np.sum(positive_ranks))
    return (rank_sum - positive_count * (positive_count + 1) / 2.0) / (
        positive_count * negative_count
    )


def precision_score_manual(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Вычисляет Precision = TP / (TP + FP) вручную.
    Вход: бинарные массивы y_true (N,) и y_pred (N,). Выход: float в [0, 1].
    """
    targets, predictions = np.asarray(y_true), np.asarray(y_pred)
    true_positives = int(np.sum((targets == 1) & (predictions == 1)))
    false_positives = int(np.sum((targets == 0) & (predictions == 1)))
    denominator = true_positives + false_positives
    return 0.0 if denominator == 0 else true_positives / denominator


def recall_score_manual(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Вычисляет Recall = TP / (TP + FN) вручную.
    Вход: бинарные массивы y_true (N,) и y_pred (N,). Выход: float в [0, 1].
    """
    targets, predictions = np.asarray(y_true), np.asarray(y_pred)
    true_positives = int(np.sum((targets == 1) & (predictions == 1)))
    false_negatives = int(np.sum((targets == 1) & (predictions == 0)))
    denominator = true_positives + false_negatives
    return 0.0 if denominator == 0 else true_positives / denominator


def fbeta_score_manual(
    y_true: np.ndarray, y_pred: np.ndarray, beta: float = 1.0
) -> float:
    """Вычисляет F-beta score вручную.
    Вход: бинарные массивы y_true, y_pred и вес полноты beta > 0. Выход: float в [0, 1].
    """
    precision = precision_score_manual(y_true, y_pred)
    recall = recall_score_manual(y_true, y_pred)
    beta_squared = beta**2
    denominator = beta_squared * precision + recall
    return (
        0.0
        if denominator == 0
        else (1.0 + beta_squared) * precision * recall / denominator
    )


def f1_score_manual(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Вычисляет F1-меру (частный случай F-beta при beta = 1.0).
    Вход: бинарные массивы y_true (N,) и y_pred (N,). Выход: float в [0, 1].
    """
    return fbeta_score_manual(y_true, y_pred, beta=1.0)


def average_precision_score_manual(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Вычисляет Average Precision (PR-AUC) вручную по ступенчатой PR-кривой.
    Вход: бинарные метки y_true (N,) и скоры y_score (N,). Выход: float в [0, 1].
    """
    targets = np.asarray(y_true)
    scores = np.asarray(y_score)
    positive_count = int(np.sum(targets == 1))
    if positive_count == 0:
        return 0.0

    sorted_targets = targets[np.argsort(scores)[::-1]]
    cumulative_tp = np.cumsum(sorted_targets)
    cumulative_fp = np.cumsum(1 - sorted_targets)
    precisions = cumulative_tp / (cumulative_tp + cumulative_fp)

    _, unique_tp_indices = np.unique(cumulative_tp, return_index=True)
    recall_change_indices = unique_tp_indices[1:]
    if len(recall_change_indices) == 0:
        return 0.0

    recalls = cumulative_tp[recall_change_indices] / positive_count
    previous_recalls = np.concatenate(([0.0], recalls[:-1]))
    step_precisions = precisions[recall_change_indices - 1]
    return float(np.sum((recalls - previous_recalls) * step_precisions))
