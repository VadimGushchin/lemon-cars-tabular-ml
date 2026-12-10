"""Кастомные линейные, вероятностные и метрические классификаторы на NumPy."""

from typing import Optional, Tuple, Union

import numpy as np


class BaseClassifier:
    """Базовый класс классификаторов с единым интерфейсом fit / predict_proba / predict."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseClassifier":
        """Обучает модель на матрице признаков X и векторе меток y.
        Вход: X (N, D), y (N,). Выход: обученный экземпляр классификатора.
        """
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Возвращает вероятности принадлежности объектов к классам.
        Вход: X (N, D). Выход: матрица вероятностей (N, C).
        """
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Предсказывает метки классов по максимуму вероятности.
        Вход: X (N, D). Выход: вектор предсказанных меток (N,).
        """
        probabilities = self.predict_proba(X)
        predicted_indices = np.argmax(probabilities, axis=1)
        return (
            self.classes_[predicted_indices]
            if getattr(self, "classes_", None) is not None
            else predicted_indices
        )

    @staticmethod
    def _ensure_array(
        X: Union[np.ndarray, list],
        y: Optional[Union[np.ndarray, list]] = None,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Преобразует входные признаки и опционально метки в массивы NumPy.
        Вход: X и опционально y. Выход: ndarray или кортеж (X_array, y_array).
        """
        feature_array = np.asarray(X)
        return (feature_array, np.asarray(y)) if y is not None else feature_array


class LogisticRegression(BaseClassifier):
    """Бинарная логистическая регрессия с mini-batch SGD оптимизацией."""

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iter: int = 1000,
        batch_size: int = 32,
        random_state: Optional[int] = None,
    ):
        """Инициализирует гиперпараметры градиентного спуска.
        Вход: learning_rate, n_iter, batch_size, random_state. Выход: None.
        """
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.batch_size = batch_size
        self.random_state = random_state
        self.weights: Optional[np.ndarray] = None
        self.bias: Optional[float] = None
        self.classes_: Optional[np.ndarray] = None

    @staticmethod
    def _sigmoid(logits: np.ndarray) -> np.ndarray:
        """Вычисляет сигмоиду с защитой от численного переполнения.
        Вход: массив логитов logits. Выход: вероятности в диапазоне (0, 1).
        """
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        """Обучает веса логистической регрессии методом mini-batch SGD.
        Вход: X (N, D), бинарные метки y (N,). Выход: обученный self.
        """
        features, targets = self._ensure_array(X, y)
        sample_count, feature_count = features.shape
        self.classes_ = np.unique(targets)
        binary_targets = (targets == self.classes_[1]).astype(float)

        generator = np.random.RandomState(self.random_state)
        self.weights = generator.randn(feature_count) * 0.01
        self.bias = 0.0

        for _ in range(self.n_iter):
            shuffled_indices = generator.permutation(sample_count)
            shuffled_features = features[shuffled_indices]
            shuffled_targets = binary_targets[shuffled_indices]

            for batch_start in range(0, sample_count, self.batch_size):
                batch_features = shuffled_features[
                    batch_start : batch_start + self.batch_size
                ]
                batch_targets = shuffled_targets[
                    batch_start : batch_start + self.batch_size
                ]
                predictions = self._sigmoid(batch_features @ self.weights + self.bias)
                errors = predictions - batch_targets
                self.weights -= (
                    self.learning_rate
                    * (batch_features.T @ errors)
                    / batch_features.shape[0]
                )
                self.bias -= self.learning_rate * float(np.mean(errors))

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Возвращает вероятности классов [P(0), P(1)].
        Вход: X (N, D). Выход: матрица вероятностей (N, 2).
        """
        features = self._ensure_array(X)
        positive_proba = self._sigmoid(features @ self.weights + self.bias)
        return np.column_stack((1.0 - positive_proba, positive_proba))


class GaussianNB(BaseClassifier):
    """Наивный байесовский классификатор с нормальным распределением признаков."""

    def __init__(self):
        """Инициализирует внутренние атрибуты распределения классов.
        Вход: None. Выход: None.
        """
        self.classes_: Optional[np.ndarray] = None
        self.theta_: Optional[np.ndarray] = None
        self.sigma_: Optional[np.ndarray] = None
        self.priors_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNB":
        """Оценивает средние, дисперсии и априорные вероятности по классам.
        Вход: X (N, D), метки y (N,). Выход: обученный self.
        """
        features, targets = self._ensure_array(X, y)
        self.classes_ = np.unique(targets)
        class_count, feature_count = len(self.classes_), features.shape[1]

        self.theta_ = np.zeros((class_count, feature_count))
        self.sigma_ = np.zeros((class_count, feature_count))
        self.priors_ = np.zeros(class_count)

        for class_index, class_label in enumerate(self.classes_):
            class_features = features[targets == class_label]
            self.theta_[class_index] = np.mean(class_features, axis=0)
            self.sigma_[class_index] = np.var(class_features, axis=0) + 1e-9
            self.priors_[class_index] = len(class_features) / len(features)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Вычисляет апостериорные вероятности классов с log-sum-exp стабилизацией.
        Вход: X (N, D). Выход: матрица вероятностей (N, C).
        """
        features = self._ensure_array(X)
        centered = features[:, np.newaxis, :] - self.theta_
        log_likelihood = -0.5 * np.sum(
            np.log(2.0 * np.pi * self.sigma_), axis=1
        ) - 0.5 * np.sum(centered**2 / self.sigma_, axis=2)
        log_probabilities = log_likelihood + np.log(self.priors_)
        stabilized = np.exp(
            log_probabilities - log_probabilities.max(axis=1, keepdims=True)
        )
        return stabilized / stabilized.sum(axis=1, keepdims=True)


class KNN(BaseClassifier):
    """Классификатор k-ближайших соседей с батчевым расчётом евклидовых расстояний."""

    def __init__(self, n_neighbors: int = 5):
        """Сохраняет число соседей k.
        Вход: n_neighbors > 0. Выход: None.
        """
        self.n_neighbors = n_neighbors
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNN":
        """Запоминает обучающую выборку и уникальные классы.
        Вход: X (N, D), метки y (N,). Выход: обученный self.
        """
        self.X_train, self.y_train = self._ensure_array(X, y)
        self.classes_ = np.unique(self.y_train)
        return self

    def predict_proba(self, X: np.ndarray, batch_size: int = 1000) -> np.ndarray:
        """Оценивает вероятности классов по долям меток среди k ближайших соседей.
        Вход: X (M, D), размер батча batch_size. Выход: матрица вероятностей (M, C).
        """
        features = self._ensure_array(X)
        test_count, class_count = features.shape[0], len(self.classes_)
        probabilities = np.zeros((test_count, class_count))
        train_squared_norms = np.sum(self.X_train**2, axis=1)

        for batch_start in range(0, test_count, batch_size):
            batch_end = min(batch_start + batch_size, test_count)
            batch_features = features[batch_start:batch_end]
            batch_squared_norms = np.sum(batch_features**2, axis=1, keepdims=True)
            distances_squared = np.maximum(
                batch_squared_norms
                + train_squared_norms
                - 2.0 * np.dot(batch_features, self.X_train.T),
                0.0,
            )
            neighbor_indices = np.argsort(distances_squared, axis=1)[
                :, : self.n_neighbors
            ]

            for local_row, indices in enumerate(neighbor_indices):
                labels, counts = np.unique(self.y_train[indices], return_counts=True)
                class_positions = np.searchsorted(self.classes_, labels)
                probabilities[batch_start + local_row, class_positions] = (
                    counts / self.n_neighbors
                )

        return probabilities
