"""Кастомные деревья решений, Random Forest, ExtraTrees и градиентный бустинг (GBDT) на NumPy."""

from collections import deque

import numpy as np
from joblib import Parallel, delayed


class Node:
    """Узел бинарного дерева решений."""

    __slots__ = ("left", "right", "feature", "threshold", "value", "impurity")

    def __init__(self):
        """Создаёт пустой узел дерева."""
        self.left: Node | None = None
        self.right: Node | None = None
        self.feature: int | None = None
        self.threshold: float | None = None
        self.value: np.ndarray | float | None = None
        self.impurity: float | None = None


class DecisionTree:
    """Базовое бинарное дерево решений с квантильными порогами (Gini / MSE) и режимом ExtraTrees."""

    def __init__(
        self,
        max_depth: int = 7,
        criterion: str = "gini",
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        extra: bool = False,
        random_state: int | None = None,
        max_bins: int = 100,
        max_features: int | float | str | None = None,
    ):
        """Инициализирует гиперпараметры построения дерева.
        Вход: глубина, критерий ('gini' | 'mse'), ограничения листьев, extra, random_state, max_bins, max_features.
        """
        self.max_depth = max_depth
        self.criterion = criterion
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.extra = extra
        self.random_state = random_state
        self.max_bins = max_bins
        self.max_features = max_features
        self._rng = np.random.RandomState(random_state)
        self.root: Node | None = None
        self.n_classes: int | None = None
        self.is_classifier = criterion == "gini"
        self.classes_: np.ndarray | None = None
        self._X: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self._n_samples: int | None = None
        self._n_features: int | None = None

    def fit(self, X: np.ndarray | list, y: np.ndarray | list) -> "DecisionTree":
        """Строит дерево решений по обучающей выборке.
        Вход: матрица X (N, D) и целевой вектор y (N,). Выход: обученный self.
        """
        feature_matrix = np.asarray(X)
        target_vector = np.asarray(y)
        self._X = feature_matrix
        self._n_samples, self._n_features = feature_matrix.shape

        if self.is_classifier:
            self.classes_ = np.unique(target_vector)
            self.n_classes = len(self.classes_)
            self._y = np.searchsorted(self.classes_, target_vector)
        else:
            self.classes_ = None
            self.n_classes = None
            self._y = target_vector

        self._max_features_ = self._parse_max_features(self._n_features)
        self.root = self._build_tree()
        self._X = None
        self._y = None
        return self

    def _parse_max_features(self, feature_count: int) -> int:
        """Преобразует max_features в целое число признаков на узел.
        Вход: общее число признаков feature_count. Выход: целое число в [1, feature_count].
        """
        if self.max_features is None:
            return feature_count
        if isinstance(self.max_features, str):
            parsers = {
                "sqrt": lambda count: int(np.sqrt(count)),
                "log2": lambda count: int(np.log2(count)),
            }
            if self.max_features not in parsers:
                raise ValueError(f"Unknown max_features: {self.max_features}")
            return max(1, parsers[self.max_features](feature_count))
        if isinstance(self.max_features, int):
            return max(1, min(self.max_features, feature_count))
        if isinstance(self.max_features, float):
            return max(1, int(self.max_features * feature_count))
        return feature_count

    def _get_features_for_node(self) -> np.ndarray:
        """Возвращает индексы признаков-кандидатов для разбиения текущего узла.
        Вход: None. Выход: 1D-массив индексов признаков.
        """
        if self._max_features_ == self._n_features:
            return np.arange(self._n_features)
        return self._rng.choice(
            self._n_features, size=self._max_features_, replace=False
        )

    def _build_tree(self) -> Node:
        """Итеративно строит дерево решений через стек узлов.
        Вход: None. Выход: корневой узел Node.
        """
        root_node = Node()
        stack = deque([(root_node, np.arange(self._n_samples), 0)])

        while stack:
            current_node, sample_indices, current_depth = stack.pop()
            node_targets = self._y[sample_indices]
            current_node.impurity = self._impurity(node_targets)

            if (
                current_depth >= self.max_depth
                or len(sample_indices) < self.min_samples_split
                or current_node.impurity == 0.0
            ):
                current_node.value = self._leaf_value(node_targets)
                continue

            best_split = self._get_best_split(sample_indices, current_node.impurity)
            if best_split is None:
                current_node.value = self._leaf_value(node_targets)
                continue

            (
                current_node.feature,
                current_node.threshold,
                left_indices,
                right_indices,
            ) = best_split
            current_node.left = Node()
            current_node.right = Node()
            stack.append((current_node.left, left_indices, current_depth + 1))
            stack.append((current_node.right, right_indices, current_depth + 1))

        return root_node

    def _get_best_split(
        self,
        sample_indices: np.ndarray,
        parent_impurity: float,
    ) -> tuple[int, float, np.ndarray, np.ndarray] | None:
        """Находит оптимальное (или случайное в режиме ExtraTrees) разбиение узла.
        Вход: sample_indices, parent_impurity. Выход: (feature, threshold, left_indices, right_indices) или None.
        """
        if len(sample_indices) < self.min_samples_split:
            return None

        candidate_features = self._get_features_for_node()
        best_gain = -np.inf
        best_split: tuple[int, float, np.ndarray, np.ndarray] | None = None

        if not self.extra:
            for feature_index in candidate_features:
                gain, threshold, left_indices, right_indices = (
                    self._evaluate_feature_fast(
                        int(feature_index), sample_indices, parent_impurity
                    )
                )
                if gain is not None and gain > best_gain:
                    best_gain = gain
                    best_split = (
                        int(feature_index),
                        threshold,
                        left_indices,
                        right_indices,
                    )
            return best_split

        sampled_count = max(1, int(np.sqrt(len(candidate_features))))
        sampled_features = self._rng.choice(
            candidate_features, size=sampled_count, replace=False
        )
        for feature_index in sampled_features:
            feature_values = self._X[sample_indices, feature_index]
            minimum_value, maximum_value = feature_values.min(), feature_values.max()
            if minimum_value == maximum_value:
                continue
            threshold = float(self._rng.uniform(minimum_value, maximum_value))
            left_mask = feature_values <= threshold
            left_indices = sample_indices[left_mask]
            right_indices = sample_indices[~left_mask]
            if (
                len(left_indices) < self.min_samples_leaf
                or len(right_indices) < self.min_samples_leaf
            ):
                continue
            gain = self._compute_gain(
                self._y[left_indices], self._y[right_indices], parent_impurity
            )
            if gain > best_gain:
                best_gain = gain
                best_split = (
                    int(feature_index),
                    threshold,
                    left_indices,
                    right_indices,
                )

        return best_split

    def _evaluate_feature_fast(
        self,
        feature_index: int,
        sample_indices: np.ndarray,
        parent_impurity: float,
    ) -> tuple[float | None, float | None, np.ndarray | None, np.ndarray | None]:
        """Оценивает пороги одного признака через сортировку и накопление статистик.
        Вход: feature_index, sample_indices, parent_impurity. Выход: (gain, threshold, left_idx, right_idx).
        """
        feature_values = self._X[sample_indices, feature_index]
        node_targets = self._y[sample_indices]
        sort_order = np.argsort(feature_values)
        sorted_values = feature_values[sort_order]
        sorted_targets = node_targets[sort_order]

        unique_values = np.unique(sorted_values)
        if len(unique_values) == 1:
            return None, None, None, None

        if len(unique_values) > self.max_bins:
            percentiles = np.linspace(0, 100, self.max_bins + 1)[1:-1]
            thresholds = np.unique(np.percentile(sorted_values, percentiles))
        else:
            thresholds = (unique_values[:-1] + unique_values[1:]) / 2.0

        total_count = len(sorted_targets)
        best_gain = -np.inf
        best_threshold: float | None = None
        best_position: int | None = None

        if self.criterion == "gini":
            total_counts = np.bincount(sorted_targets, minlength=self.n_classes)
            left_counts = np.zeros(self.n_classes, dtype=np.int64)
            position = 0
            for threshold in thresholds:
                next_position = int(
                    np.searchsorted(sorted_values, threshold, side="right")
                )
                if next_position == position:
                    continue
                left_counts += np.bincount(
                    sorted_targets[position:next_position], minlength=self.n_classes
                )
                position = next_position
                right_count = total_count - position
                if (
                    position < self.min_samples_leaf
                    or right_count < self.min_samples_leaf
                ):
                    continue
                left_gini = 1.0 - np.sum((left_counts / position) ** 2)
                right_gini = 1.0 - np.sum(
                    ((total_counts - left_counts) / right_count) ** 2
                )
                gain = (
                    parent_impurity
                    - (position * left_gini + right_count * right_gini) / total_count
                )
                if gain > best_gain:
                    best_gain, best_threshold, best_position = (
                        float(gain),
                        float(threshold),
                        position,
                    )
        else:
            total_sum = float(np.sum(sorted_targets))
            total_sum_sq = float(np.sum(sorted_targets**2))
            left_sum, left_sum_sq, position = 0.0, 0.0, 0
            for threshold in thresholds:
                next_position = int(
                    np.searchsorted(sorted_values, threshold, side="right")
                )
                if next_position == position:
                    continue
                segment = sorted_targets[position:next_position]
                left_sum += float(np.sum(segment))
                left_sum_sq += float(np.sum(segment**2))
                position = next_position
                right_count = total_count - position
                if (
                    position < self.min_samples_leaf
                    or right_count < self.min_samples_leaf
                ):
                    continue
                left_var = (left_sum_sq / position) - (left_sum / position) ** 2
                right_var = ((total_sum_sq - left_sum_sq) / right_count) - (
                    (total_sum - left_sum) / right_count
                ) ** 2
                gain = (
                    parent_impurity
                    - (position * left_var + right_count * right_var) / total_count
                )
                if gain > best_gain:
                    best_gain, best_threshold, best_position = (
                        float(gain),
                        float(threshold),
                        position,
                    )

        if best_position is None:
            return None, None, None, None
        return (
            best_gain,
            best_threshold,
            sample_indices[sort_order[:best_position]],
            sample_indices[sort_order[best_position:]],
        )

    def _impurity(self, targets: np.ndarray) -> float:
        """Вычисляет меру нечистоты узла (Gini или дисперсию MSE).
        Вход: массив целей targets. Выход: неотрицательный float.
        """
        if len(targets) == 0:
            return 0.0
        if self.criterion == "gini":
            probabilities = np.bincount(targets, minlength=self.n_classes) / len(
                targets
            )
            return float(1.0 - np.sum(probabilities**2))
        return float(np.var(targets))

    def _compute_gain(
        self,
        left_targets: np.ndarray,
        right_targets: np.ndarray,
        parent_impurity: float,
    ) -> float:
        """Вычисляет прирост информации при разбиении на левую и правую ветви.
        Вход: left_targets, right_targets, parent_impurity. Выход: float gain.
        """
        left_count, right_count = len(left_targets), len(right_targets)
        if left_count == 0 or right_count == 0:
            return -np.inf
        weighted_impurity = (
            left_count * self._impurity(left_targets)
            + right_count * self._impurity(right_targets)
        ) / (left_count + right_count)
        return parent_impurity - weighted_impurity

    def _leaf_value(self, targets: np.ndarray) -> np.ndarray | float:
        """Возвращает предсказание листа: распределение классов или среднее.
        Вход: массив целей targets. Выход: ndarray (C,) для классификации или float для регрессии.
        """
        if self.is_classifier:
            if len(targets) == 0:
                return np.ones(self.n_classes) / self.n_classes
            counts = np.bincount(targets, minlength=self.n_classes)
            return counts / np.sum(counts)
        return float(np.mean(targets)) if len(targets) > 0 else 0.0

    def _traverse(self, sample: np.ndarray) -> Node:
        """Спускается от корня до листового узла для одного объекта.
        Вход: вектор признаков sample (D,). Выход: листовой Node.
        """
        node = self.root
        while node.left is not None and node.right is not None:
            node = node.left if sample[node.feature] <= node.threshold else node.right
        return node

    def predict_proba(self, X: np.ndarray | list) -> np.ndarray:
        """Возвращает матрицу вероятностей классов для классификационного дерева.
        Вход: X (N, D). Выход: ndarray (N, C).
        """
        if not self.is_classifier:
            raise NotImplementedError("predict_proba only for classifier")
        feature_matrix = np.asarray(X)
        return np.array([self._traverse(sample).value for sample in feature_matrix])

    def predict(self, X: np.ndarray | list) -> np.ndarray:
        """Возвращает предсказанные метки классов или вещественные значения.
        Вход: X (N, D). Выход: 1D-массив предсказаний (N,).
        """
        feature_matrix = np.asarray(X)
        if self.is_classifier:
            predicted_indices = np.array(
                [
                    int(np.argmax(self._traverse(sample).value))
                    for sample in feature_matrix
                ]
            )
            return (
                self.classes_[predicted_indices]
                if self.classes_ is not None
                else predicted_indices
            )
        return np.array(
            [float(self._traverse(sample).value) for sample in feature_matrix]
        )


class DecisionTreeClassifier(DecisionTree):
    """Дерево решений для классификации по критерию Джини."""

    def __init__(
        self,
        max_depth: int = 7,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        extra: bool = False,
        random_state: int | None = None,
        max_bins: int = 100,
        max_features: int | float | str | None = None,
    ):
        """Инициализирует классификационное дерево с criterion='gini'."""
        super().__init__(
            max_depth=max_depth,
            criterion="gini",
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            extra=extra,
            random_state=random_state,
            max_bins=max_bins,
            max_features=max_features,
        )


class DecisionTreeRegressor(DecisionTree):
    """Дерево решений для регрессии по критерию MSE."""

    def __init__(
        self,
        max_depth: int = 7,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        extra: bool = False,
        random_state: int | None = None,
        max_bins: int = 100,
        max_features: int | float | str | None = None,
    ):
        """Инициализирует регрессионное дерево с criterion='mse'."""
        super().__init__(
            max_depth=max_depth,
            criterion="mse",
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            extra=extra,
            random_state=random_state,
            max_bins=max_bins,
            max_features=max_features,
        )


class RandomForestClassifier:
    """Случайный лес для классификации с параллельным обучением через joblib."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 7,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str | int | float = "sqrt",
        bootstrap: bool = True,
        random_state: int | None = None,
        extra: bool = False,
        n_jobs: int = -1,
        max_bins: int = 100,
    ):
        """Инициализирует параметры ансамбля случайного леса.
        Вход: число деревьев, глубина, ограничения разбиений, max_features, bootstrap, extra, n_jobs, max_bins.
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.extra = extra
        self.n_jobs = n_jobs
        self.max_bins = max_bins
        self.trees: list[DecisionTreeClassifier] = []
        self._rng = np.random.RandomState(random_state)
        self.classes_: np.ndarray | None = None
        self.n_classes: int | None = None

    def _train_tree(
        self,
        feature_matrix: np.ndarray,
        encoded_targets: np.ndarray,
        sample_indices: np.ndarray,
        seed: int,
    ) -> DecisionTreeClassifier:
        """Обучает одно дерево ансамбля на заданном подмножестве индексов.
        Вход: feature_matrix, encoded_targets, sample_indices, seed. Выход: обученный DecisionTreeClassifier.
        """
        tree = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            extra=self.extra,
            random_state=seed,
            max_bins=self.max_bins,
            max_features=self.max_features,
        )
        return tree.fit(feature_matrix[sample_indices], encoded_targets[sample_indices])

    def fit(
        self, X: np.ndarray | list, y: np.ndarray | list
    ) -> "RandomForestClassifier":
        """Обучает ансамбль деревьев (параллельно при n_jobs != 1).
        Вход: X (N, D), метки y (N,). Выход: обученный self.
        """
        feature_matrix, target_vector = np.asarray(X), np.asarray(y)
        sample_count = feature_matrix.shape[0]
        self.classes_ = np.unique(target_vector)
        self.n_classes = len(self.classes_)
        encoded_targets = np.searchsorted(self.classes_, target_vector)
        base_seed = 0 if self.random_state is None else self.random_state

        tasks = [
            (
                feature_matrix,
                encoded_targets,
                self._rng.choice(sample_count, size=sample_count, replace=True)
                if self.bootstrap
                else np.arange(sample_count),
                base_seed + tree_index,
            )
            for tree_index in range(self.n_estimators)
        ]

        if self.n_jobs != 1:
            self.trees = Parallel(n_jobs=self.n_jobs)(
                delayed(self._train_tree)(*task) for task in tasks
            )
        else:
            self.trees = [self._train_tree(*task) for task in tasks]
        return self

    def predict_proba(self, X: np.ndarray | list) -> np.ndarray:
        """Усредняет предсказанные вероятности классов по всем деревьям леса.
        Вход: X (N, D). Выход: матрица вероятностей (N, C).
        """
        feature_matrix = np.asarray(X)
        probabilities = np.zeros((len(feature_matrix), self.n_classes))
        for tree in self.trees:
            probabilities += tree.predict_proba(feature_matrix)
        return probabilities / len(self.trees)

    def predict(self, X: np.ndarray | list) -> np.ndarray:
        """Возвращает предсказанные метки классов по максимуму усреднённой вероятности.
        Вход: X (N, D). Выход: 1D-массив меток (N,).
        """
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class ExtraTreesClassifier(RandomForestClassifier):
    """Ансамбль экстремально случайных деревьев (extra=True, bootstrap=False по умолчанию)."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 7,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str | int | float = "sqrt",
        bootstrap: bool = False,
        random_state: int | None = None,
        n_jobs: int = -1,
        max_bins: int = 100,
    ):
        """Инициализирует ExtraTreesClassifier поверх RandomForestClassifier с extra=True."""
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=bootstrap,
            random_state=random_state,
            extra=True,
            n_jobs=n_jobs,
            max_bins=max_bins,
        )


class GBDTClassifier:
    """Градиентный бустинг для бинарной классификации на антиградиенте BCE."""

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        max_bins: int = 100,
        subsample: float = 1.0,
        random_state: int | None = None,
    ):
        """Инициализирует гиперпараметры градиентного бустинга.
        Вход: число деревьев, learning_rate, параметры деревьев, subsample, random_state.
        """
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_bins = max_bins
        self.subsample = subsample
        self.random_state = random_state
        self.trees: list[DecisionTreeRegressor] = []
        self.initial_prediction: float | None = None
        self.classes_: np.ndarray | None = None
        self._rng = np.random.RandomState(random_state)

    @staticmethod
    def _sigmoid(logits: np.ndarray) -> np.ndarray:
        """Преобразует логиты в вероятности через устойчивую сигмоиду.
        Вход: массив logits. Выход: вероятности в (0, 1).
        """
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0)))

    def _negative_gradient(
        self, binary_targets: np.ndarray, raw_predictions: np.ndarray
    ) -> np.ndarray:
        """Вычисляет антиградиент бинарной кросс-энтропии: y - sigmoid(z).
        Вход: binary_targets (N,), raw_predictions (N,). Выход: вектор остатков (N,).
        """
        return binary_targets - self._sigmoid(raw_predictions)

    @staticmethod
    def _initialize_prediction(binary_targets: np.ndarray) -> float:
        """Возвращает начальный логит log(p / (1 - p)) по доле положительного класса.
        Вход: binary_targets (N,). Выход: float.
        """
        mean_probability = float(np.clip(np.mean(binary_targets), 1e-15, 1.0 - 1e-15))
        return float(np.log(mean_probability / (1.0 - mean_probability)))

    def _prepare_data(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Проверяет бинарность задачи и кодирует метки в {0, 1}.
        Вход: X (N, D), y (N,). Выход: кортеж (feature_matrix, binary_targets).
        """
        feature_matrix, target_vector = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(target_vector)
        if len(self.classes_) != 2:
            raise ValueError("Only binary classification supported")
        return feature_matrix, (target_vector == self.classes_[1]).astype(int)

    def _create_tree(self) -> DecisionTreeRegressor:
        """Создаёт базовое регрессионное дерево для текущей итерации бустинга.
        Вход: None. Выход: новый экземпляр DecisionTreeRegressor.
        """
        tree_seed = (
            int(self._rng.randint(0, 2**31 - 1))
            if self.random_state is not None
            else None
        )
        return DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            max_bins=self.max_bins,
            random_state=tree_seed,
        )

    def _subsample_data(
        self,
        feature_matrix: np.ndarray,
        residuals: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Выбирает случайную подвыборку без возвращения при subsample < 1.0.
        Вход: feature_matrix (N, D), residuals (N,). Выход: (sampled_features, sampled_residuals).
        """
        if self.subsample < 1.0:
            subset_size = int(self.subsample * len(feature_matrix))
            subset_indices = self._rng.choice(
                len(feature_matrix), subset_size, replace=False
            )
            return feature_matrix[subset_indices], residuals[subset_indices]
        return feature_matrix, residuals

    def _update_predictions(self, feature_matrix: np.ndarray) -> np.ndarray:
        """Суммирует базовый логит и вклады всех обученных деревьев.
        Вход: feature_matrix (N, D). Выход: вектор сырых логитов (N,).
        """
        raw_predictions = np.full(
            len(feature_matrix), self.initial_prediction, dtype=float
        )
        for tree in self.trees:
            raw_predictions += self.learning_rate * tree.predict(feature_matrix)
        return raw_predictions

    @staticmethod
    def _calculate_gini(binary_targets: np.ndarray, probabilities: np.ndarray) -> float:
        """Вычисляет коэффициент Джини (2 * AUC - 1) по убыванию вероятностей.
        Вход: binary_targets (N,), probabilities (N,). Выход: float Gini.
        """
        positive_count = int(np.sum(binary_targets))
        negative_count = len(binary_targets) - positive_count
        if positive_count == 0 or negative_count == 0:
            return 0.0
        sorted_targets = binary_targets[np.argsort(probabilities)[::-1]]
        cumulative_positives = np.cumsum(sorted_targets)
        roc_auc = float(np.sum(cumulative_positives[sorted_targets == 0])) / (
            positive_count * negative_count
        )
        return 2.0 * roc_auc - 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GBDTClassifier":
        """Последовательно обучает деревья регрессии на остатках BCE.
        Вход: X (N, D), бинарные метки y (N,). Выход: обученный self.
        """
        feature_matrix, binary_targets = self._prepare_data(X, y)
        self.trees = []
        self.initial_prediction = self._initialize_prediction(binary_targets)
        current_predictions = np.full(
            len(feature_matrix), self.initial_prediction, dtype=float
        )

        for _ in range(self.n_estimators):
            residuals = self._negative_gradient(binary_targets, current_predictions)
            sampled_features, sampled_residuals = self._subsample_data(
                feature_matrix, residuals
            )
            tree = self._create_tree().fit(sampled_features, sampled_residuals)
            current_predictions += self.learning_rate * tree.predict(feature_matrix)
            self.trees.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Возвращает вероятности классов [P(0), P(1)].
        Вход: X (N, D). Выход: ndarray (N, 2).
        """
        positive_proba = self._sigmoid(self._update_predictions(np.asarray(X)))
        return np.column_stack((1.0 - positive_proba, positive_proba))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Возвращает предсказанные метки классов.
        Вход: X (N, D). Выход: 1D-массив меток (N,).
        """
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def staged_score(self, X: np.ndarray, y: np.ndarray) -> list[float]:
        """Возвращает последовательность значений Gini после каждого дерева ансамбля.
        Вход: X (N, D), метки y (N,). Выход: список float длины n_estimators.
        """
        feature_matrix = np.asarray(X)
        binary_targets = (np.asarray(y) == self.classes_[1]).astype(int)
        raw_predictions = np.full(
            len(feature_matrix), self.initial_prediction, dtype=float
        )
        scores: list[float] = []
        for tree in self.trees:
            raw_predictions += self.learning_rate * tree.predict(feature_matrix)
            scores.append(
                self._calculate_gini(binary_targets, self._sigmoid(raw_predictions))
            )
        return scores

    def get_params(self, deep: bool = True) -> dict:
        """Возвращает словарь гиперпараметров для совместимости со sklearn / Optuna.
        Вход: флаг deep. Выход: словарь параметров.
        """
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "max_bins": self.max_bins,
            "subsample": self.subsample,
            "random_state": self.random_state,
        }

    def set_params(self, **params) -> "GBDTClassifier":
        """Устанавливает гиперпараметры модели.
        Вход: именованные аргументы params. Выход: self.
        """
        for param_name, param_value in params.items():
            setattr(self, param_name, param_value)
        return self
