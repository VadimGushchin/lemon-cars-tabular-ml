"""Двуслойный перцептрон (MLP) на NumPy с ручным Backpropagation, SGD/Adam и Early Stopping."""

from typing import Dict, Iterator, Optional, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

RANDOM_SEED = 42


class MLP:
    """Двуслойный перцептрон для бинарной классификации (активации sigmoid/relu/cos/tanh/elu, SGD/Adam)."""

    def __init__(
        self,
        n_hidden: int = 100,
        activation_func: str = "sigmoid",
        learning_rate: float = 0.01,
        optimizer: str = "sgd",
    ):
        """Инициализирует архитектуру скрытого слоя и параметры оптимизации.
        Вход: n_hidden, activation_func, learning_rate, optimizer ('sgd' | 'adam').
        """
        self.n_hidden = n_hidden
        self.activation_func = activation_func
        self.learning_rate = learning_rate
        self.optimizer = optimizer
        self.W1: Optional[np.ndarray] = None
        self.b1: Optional[np.ndarray] = None
        self.W2: Optional[np.ndarray] = None
        self.b2: Optional[np.ndarray] = None
        self.classes_: np.ndarray = np.array([0, 1])
        self.first_moment: Dict[str, np.ndarray] = {}
        self.second_moment: Dict[str, np.ndarray] = {}
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.alpha = 1.0

    @staticmethod
    def _get_scale(input_dim: int, output_dim: int, activation_func: str) -> float:
        """Возвращает масштаб инициализации весов (Xavier для sigmoid/tanh, He для relu/cos/elu/softmax).
        Вход: input_dim, output_dim, activation_func. Выход: float-масштаб.
        """
        if activation_func in ("sigmoid", "tanh"):
            return float(np.sqrt(2.0 / (input_dim + output_dim)))
        if activation_func in ("relu", "cos", "elu", "softmax"):
            return float(np.sqrt(2.0 / input_dim))
        return 0.01

    def _weights_initialization(self, feature_dim: int) -> None:
        """Инициализирует матрицы весов W1, W2 и нулевые смещения b1, b2.
        Вход: число входных признаков feature_dim. Выход: None.
        """
        np.random.seed(RANDOM_SEED)
        scale_first = self._get_scale(feature_dim, self.n_hidden, self.activation_func)
        scale_second = self._get_scale(self.n_hidden, 1, self.activation_func)
        self.W1 = np.random.randn(feature_dim, self.n_hidden) * scale_first
        self.b1 = np.zeros((1, self.n_hidden))
        self.W2 = np.random.randn(self.n_hidden, 1) * scale_second
        self.b2 = np.zeros((1, 1))

    def _activation(self, pre_activation: np.ndarray) -> np.ndarray:
        """Применяет выбранную функцию активации скрытого слоя.
        Вход: pre_activation (B, H). Выход: активированный тензор (B, H).
        """
        if self.activation_func == "sigmoid":
            return 1.0 / (1.0 + np.exp(-np.clip(pre_activation, -500.0, 500.0)))
        if self.activation_func == "relu":
            return np.maximum(0.0, pre_activation)
        if self.activation_func == "cos":
            return np.cos(pre_activation)
        if self.activation_func == "tanh":
            return np.tanh(pre_activation)
        if self.activation_func == "elu":
            clipped = np.clip(pre_activation, -500.0, 500.0)
            return np.where(
                clipped > 0.0, clipped, self.alpha * (np.exp(clipped) - 1.0)
            )
        raise ValueError(f"Unknown activation function: {self.activation_func}")

    def _activation_deriv(
        self, pre_activation: np.ndarray, activated_output: np.ndarray
    ) -> np.ndarray:
        """Вычисляет производную функции активации по пред-активации.
        Вход: pre_activation (B, H), activated_output (B, H). Выход: производная (B, H).
        """
        if self.activation_func == "sigmoid":
            return activated_output * (1.0 - activated_output)
        if self.activation_func == "relu":
            return (pre_activation > 0.0).astype(float)
        if self.activation_func == "cos":
            return -np.sin(pre_activation)
        if self.activation_func == "tanh":
            return 1.0 - activated_output**2
        if self.activation_func == "elu":
            return np.where(pre_activation > 0.0, 1.0, activated_output + self.alpha)
        raise ValueError(f"Unknown activation function: {self.activation_func}")

    def _forward(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Выполняет прямой проход по двум слоям сети.
        Вход: X (B, D). Выход: кортеж (Z1, A1, Z2, A2) с выходной вероятностью A2 (B, 1).
        """
        hidden_logits = X @ self.W1 + self.b1
        hidden_activations = self._activation(hidden_logits)
        output_logits = np.clip(hidden_activations @ self.W2 + self.b2, -500.0, 500.0)
        output_probabilities = 1.0 / (1.0 + np.exp(-output_logits))
        return hidden_logits, hidden_activations, output_logits, output_probabilities

    @staticmethod
    def _compute_loss(targets: np.ndarray, output_probabilities: np.ndarray) -> float:
        """Вычисляет среднюю бинарную кросс-энтропию по батчу.
        Вход: targets (B, 1), output_probabilities (B, 1). Выход: float loss.
        """
        eps = 1e-15
        return float(
            -np.mean(
                targets * np.log(output_probabilities + eps)
                + (1.0 - targets) * np.log(1.0 - output_probabilities + eps)
            )
        )

    def _backward(
        self,
        X: np.ndarray,
        targets: np.ndarray,
        hidden_logits: np.ndarray,
        hidden_activations: np.ndarray,
        output_logits: np.ndarray,
        output_probabilities: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Вычисляет аналитические градиенты функции потерь по всем параметрам.
        Вход: X, targets и промежуточные тензоры forward. Выход: словарь градиентов {'dW1', 'db1', 'dW2', 'db2'}.
        """
        batch_size = X.shape[0]
        output_delta = output_probabilities - targets.reshape(-1, 1)
        grad_w2 = (hidden_activations.T @ output_delta) / batch_size
        grad_b2 = np.mean(output_delta, axis=0, keepdims=True)
        hidden_delta = (output_delta @ self.W2.T) * self._activation_deriv(
            hidden_logits, hidden_activations
        )
        grad_w1 = (X.T @ hidden_delta) / batch_size
        grad_b1 = np.mean(hidden_delta, axis=0, keepdims=True)
        return {"dW1": grad_w1, "db1": grad_b1, "dW2": grad_w2, "db2": grad_b2}

    def _update_params(
        self, grads: Dict[str, np.ndarray], step: Optional[int] = None
    ) -> Optional[int]:
        """Обновляет веса сети с помощью SGD или Adam.
        Вход: словарь градиентов grads, текущий шаг step (для Adam). Выход: следующий шаг step или None.
        """
        parameter_map = {"dW1": "W1", "db1": "b1", "dW2": "W2", "db2": "b2"}
        if self.optimizer == "sgd":
            for grad_key, attr_name in parameter_map.items():
                setattr(
                    self,
                    attr_name,
                    getattr(self, attr_name) - self.learning_rate * grads[grad_key],
                )
            return None

        if self.optimizer == "adam":
            if not self.first_moment:
                for grad_key, grad_value in grads.items():
                    self.first_moment[grad_key] = np.zeros_like(grad_value)
                    self.second_moment[grad_key] = np.zeros_like(grad_value)
            current_step = 1 if step is None else step
            for grad_key, attr_name in parameter_map.items():
                self.first_moment[grad_key] = (
                    self.beta1 * self.first_moment[grad_key]
                    + (1.0 - self.beta1) * grads[grad_key]
                )
                self.second_moment[grad_key] = self.beta2 * self.second_moment[
                    grad_key
                ] + (1.0 - self.beta2) * (grads[grad_key] ** 2)
                corrected_first = self.first_moment[grad_key] / (
                    1.0 - self.beta1**current_step
                )
                corrected_second = self.second_moment[grad_key] / (
                    1.0 - self.beta2**current_step
                )
                update = (
                    self.learning_rate
                    * corrected_first
                    / (np.sqrt(corrected_second) + self.epsilon)
                )
                setattr(self, attr_name, getattr(self, attr_name) - update)
            return current_step + 1

        raise ValueError(f"Unknown optimizer: {self.optimizer}")

    @staticmethod
    def _create_batches(
        X: np.ndarray, y: np.ndarray, batch_size: int
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Генерирует перемешанные мини-батчи заданного размера.
        Вход: X (N, D), y (N, 1), batch_size. Выход: итератор пар (X_batch, y_batch).
        """
        sample_count = X.shape[0]
        shuffled_indices = np.random.permutation(sample_count)
        for batch_start in range(0, sample_count, batch_size):
            batch_indices = shuffled_indices[batch_start : batch_start + batch_size]
            yield X[batch_indices], y[batch_indices].reshape(-1, 1)

    def _train_epoch(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        step: Optional[int] = None,
    ) -> Tuple[float, Optional[int]]:
        """Выполняет одну эпоху обучения по всем мини-батчам.
        Вход: X, y, batch_size, step. Выход: (средний loss за эпоху, обновлённый step).
        """
        total_loss = 0.0
        batch_count = 0
        for batch_features, batch_targets in self._create_batches(X, y, batch_size):
            hidden_logits, hidden_activations, output_logits, output_probabilities = (
                self._forward(batch_features)
            )
            total_loss += self._compute_loss(batch_targets, output_probabilities)
            batch_count += 1
            grads = self._backward(
                batch_features,
                batch_targets,
                hidden_logits,
                hidden_activations,
                output_logits,
                output_probabilities,
            )
            step = self._update_params(grads, step)
        return total_loss / batch_count, step

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Возвращает вероятности классов [P(0), P(1)].
        Вход: X (N, D). Выход: ndarray (N, 2).
        """
        _, _, _, output_probabilities = self._forward(np.asarray(X))
        positive_proba = output_probabilities.ravel()
        return np.column_stack((1.0 - positive_proba, positive_proba))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Предсказывает бинарные метки классов по порогу вероятности.
        Вход: X (N, D), threshold в (0, 1). Выход: 1D-массив меток (N,).
        """
        positive_proba = self.predict_proba(X)[:, 1]
        return self.classes_[(positive_proba >= threshold).astype(int)]

    def _validate(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        """Вычисляет коэффициент Джини на валидационной выборке.
        Вход: X_val (M, D), y_val (M, 1). Выход: float Gini.
        """
        probabilities = self.predict_proba(X_val)[:, 1]
        return float(2.0 * roc_auc_score(y_val, probabilities) - 1.0)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        verbose: bool = True,
        early_stopping_patience: int = 30,
        early_stopping_min_delta: float = 1e-4,
        restore_best_weights: bool = True,
    ) -> "MLP":
        """Обучает перцептрон с независимым от verbose Early Stopping и восстановлением лучших весов.
        Вход: X, y, опционально X_val, y_val, epochs, batch_size, verbose и параметры ранней остановки. Выход: self.
        """
        feature_matrix = np.asarray(X)
        target_vector = np.asarray(y).reshape(-1, 1)
        self.classes_ = np.unique(target_vector)
        val_features = None if X_val is None else np.asarray(X_val)
        val_targets = None if y_val is None else np.asarray(y_val).reshape(-1, 1)

        self._weights_initialization(feature_matrix.shape[1])
        step: Optional[int] = 1 if self.optimizer == "adam" else None
        self.first_moment, self.second_moment = {}, {}
        best_gini, patience_counter = -np.inf, 0
        best_weights: Optional[Dict[str, np.ndarray]] = None

        for epoch_index in range(epochs):
            average_loss, step = self._train_epoch(
                feature_matrix, target_vector, batch_size, step
            )
            if val_features is not None and val_targets is not None:
                val_gini = self._validate(val_features, val_targets)
                if verbose:
                    print(
                        f"Epoch {epoch_index + 1:3d} | Loss: {average_loss:.4f} | Val Gini: {val_gini:.4f}"
                    )
                if val_gini > best_gini + early_stopping_min_delta:
                    best_gini, patience_counter = val_gini, 0
                    if restore_best_weights:
                        best_weights = {
                            "W1": self.W1.copy(),
                            "b1": self.b1.copy(),
                            "W2": self.W2.copy(),
                            "b2": self.b2.copy(),
                        }
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        if verbose:
                            print(f"Early stopping at epoch {epoch_index + 1}")
                        break
            elif verbose:
                print(f"Epoch {epoch_index + 1:3d} | Loss: {average_loss:.4f}")

        if restore_best_weights and best_weights is not None:
            self.W1, self.b1 = best_weights["W1"], best_weights["b1"]
            self.W2, self.b2 = best_weights["W2"], best_weights["b2"]

        return self
