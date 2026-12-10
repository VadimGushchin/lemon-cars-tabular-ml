"""Временное разбиение, очистка данных, генерация и отбор табличных признаков."""

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

DEFAULT_TIME_COLUMNS: tuple[str, ...] = (
    "month",
    "year",
    "days_since_start",
    "is_weekend",
    "month_sin",
    "month_cos",
)
FIXED_PRODUCT_PAIRS: tuple[tuple[str, str], ...] = (
    ("VehOdo", "VehicleAge"),
    ("VehBCost", "VehOdo"),
    ("VehBCost", "VehicleAge"),
    ("WarrantyCost", "VehicleAge"),
    ("VehBCost", "WarrantyCost"),
    ("MMRCurrentRetailAveragePrice", "VehicleAge"),
    ("MMRCurrentRetailAveragePrice", "VehOdo"),
    ("MMRAcquisitionRetailAveragePrice", "VehOdo"),
)


def train_val_test_data_split(
    data: pd.DataFrame,
    method: str = "unique_dates",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Разделяет выборку на train, validation и test по хронологии PurchDate.
    Вход: data с колонкой PurchDate, method ('unique_dates' | 'quantile' | 'index'). Выход: кортеж (train, val, test).
    """
    sorted_frame = data.copy()
    sorted_frame["PurchDate"] = pd.to_datetime(sorted_frame["PurchDate"])
    sorted_frame = sorted_frame.sort_values("PurchDate").reset_index(drop=True)

    if method == "unique_dates":
        unique_dates = sorted_frame["PurchDate"].unique()
        train_cutoff = unique_dates[len(unique_dates) // 3]
        validation_cutoff = unique_dates[2 * len(unique_dates) // 3]
        train_part = sorted_frame[sorted_frame["PurchDate"] <= train_cutoff].copy()
        validation_part = sorted_frame[
            (sorted_frame["PurchDate"] > train_cutoff)
            & (sorted_frame["PurchDate"] <= validation_cutoff)
        ].copy()
        test_part = sorted_frame[sorted_frame["PurchDate"] > validation_cutoff].copy()
        return train_part, validation_part, test_part

    if method == "quantile":
        validation_cutoff = pd.to_datetime(sorted_frame["PurchDate"].quantile(1 / 3))
        test_cutoff = pd.to_datetime(sorted_frame["PurchDate"].quantile(2 / 3))
        train_part = sorted_frame[sorted_frame["PurchDate"] < validation_cutoff].copy()
        validation_part = sorted_frame[
            (sorted_frame["PurchDate"] >= validation_cutoff)
            & (sorted_frame["PurchDate"] < test_cutoff)
        ].copy()
        test_part = sorted_frame[sorted_frame["PurchDate"] >= test_cutoff].copy()
        return train_part, validation_part, test_part

    if method == "index":
        total_rows = len(sorted_frame)
        train_end = total_rows // 3
        validation_end = 2 * total_rows // 3
        return (
            sorted_frame.iloc[:train_end].copy(),
            sorted_frame.iloc[train_end:validation_end].copy(),
            sorted_frame.iloc[validation_end:].copy(),
        )

    raise ValueError(
        f"Unknown split method: {method}. Use 'unique_dates', 'quantile', or 'index'."
    )


def clean_model_from_sub_and_trim(row: pd.Series) -> object:
    """Удаляет из Model слова, уже присутствующие в SubModel и Trim.
    Вход: строка DataFrame с колонками Model, SubModel, Trim. Выход: очищенная строка или исходное нестроковое значение.
    """
    words_to_remove = set()
    for source_column in ("SubModel", "Trim"):
        source_value = row.get(source_column)
        if isinstance(source_value, str):
            words_to_remove.update(source_value.split())

    model_value = row.get("Model")
    if not isinstance(model_value, str):
        return model_value
    cleaned_words = [
        word for word in model_value.split() if word not in words_to_remove
    ]
    return " ".join(cleaned_words)


def add_datetime_features(
    data: pd.DataFrame, date_col: str = "PurchDate"
) -> pd.DataFrame:
    """Извлекает календарные признаки из колонки даты.
    Вход: data и имя колонки date_col. Выход: копия DataFrame с колонками year, month, dayofweek, is_weekend.
    """
    enriched_frame = data.copy()
    enriched_frame[date_col] = pd.to_datetime(enriched_frame[date_col])
    enriched_frame["year"] = enriched_frame[date_col].dt.year
    enriched_frame["month"] = enriched_frame[date_col].dt.month
    enriched_frame["dayofweek"] = enriched_frame[date_col].dt.dayofweek
    enriched_frame["is_weekend"] = (enriched_frame[date_col].dt.dayofweek >= 5).astype(
        int
    )
    return enriched_frame


def add_days_since_start(
    data: pd.DataFrame, min_date: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Считает число дней от опорной даты train (без утечки на val/test).
    Вход: data с PurchDate и опорная min_date (из train). Выход: копия DataFrame с колонкой days_since_start.
    """
    enriched_frame = data.copy()
    reference_date = enriched_frame["PurchDate"].min() if min_date is None else min_date
    enriched_frame["days_since_start"] = (
        enriched_frame["PurchDate"] - reference_date
    ).dt.days
    return enriched_frame


def add_cyclic_month(data: pd.DataFrame) -> pd.DataFrame:
    """Кодирует месяц года через синус и косинус.
    Вход: data с колонкой month (1..12). Выход: копия DataFrame с колонками month_sin и month_cos.
    """
    enriched_frame = data.copy()
    angle = 2 * np.pi * enriched_frame["month"] / 12
    enriched_frame["month_sin"] = np.sin(angle)
    enriched_frame["month_cos"] = np.cos(angle)
    return enriched_frame


def preprocess_split(data: pd.DataFrame, base_date: pd.Timestamp) -> pd.DataFrame:
    """Добавляет days_since_start от base_date и циклические признаки месяца.
    Вход: сплит data и опорная дата train base_date. Выход: DataFrame с временными признаками.
    """
    return add_cyclic_month(add_days_since_start(data, min_date=base_date))


def get_price_cols(
    data: pd.DataFrame, keywords: tuple[str, ...] = ("price", "cost")
) -> list[str]:
    """Находит числовые ценовые колонки по ключевым словам в названии.
    Вход: data и кортеж keywords. Выход: список подходящих имён колонок.
    """
    return [
        column
        for column in data.columns
        if any(keyword in column.lower() for keyword in keywords)
    ]


def generate_diff_pairs(
    cols: Sequence[str], ordered: bool = False
) -> list[tuple[str, str]]:
    """Генерирует пары колонок для вычисления разностей без симметричных дублей по умолчанию.
    Вход: последовательность cols, флаг ordered (True для направленных пар). Выход: список кортежей (first, second).
    """
    column_list = list(cols)
    if ordered:
        return [
            (first, second)
            for first in column_list
            for second in column_list
            if first != second
        ]
    return [
        (column_list[first_index], column_list[second_index])
        for first_index in range(len(column_list))
        for second_index in range(first_index + 1, len(column_list))
    ]


def generate_product_pairs(data: pd.DataFrame, time_cols: Iterable[str] | None = None) -> list[tuple[str, str]]:
    """Формирует список пар признаков для мультипликативных взаимодействий по доступным колонкам.
    Вход: data и опциональный набор time_cols. Выход: список кортежей (first_column, second_column).
    """
    available_columns = set(data.columns)
    selected_time_columns = [
        column for column in (DEFAULT_TIME_COLUMNS if time_cols is None else time_cols) if column in available_columns
    ]
    valid_fixed_pairs = [
        (first, second)
        for first, second in FIXED_PRODUCT_PAIRS
        if first in available_columns and second in available_columns
    ]
    price_columns = get_price_cols(data)
    temporal_price_pairs = [(time_col, price_col) for time_col in selected_time_columns for price_col in price_columns]
    return valid_fixed_pairs + temporal_price_pairs


def collect_feature_names(feature_union: object, X_sample: pd.DataFrame) -> list[str]:
    """Собирает имена выходных признаков из FeatureUnion (при необходимости обучая на X_sample).
    Вход: feature_union и обучающий срез X_sample. Выход: плоский список имён всех признаков.
    """
    collected_names: list[str] = []
    for transformer_name, transformer in feature_union.transformer_list:
        if hasattr(transformer, "get_feature_names_out"):
            try:
                transformer_names = transformer.get_feature_names_out()
            except Exception:
                transformer.fit(X_sample)
                transformer_names = transformer.get_feature_names_out()
        elif hasattr(transformer, "feature_names_"):
            transformer_names = transformer.feature_names_
        else:
            feature_count = transformer.fit_transform(X_sample).shape[1]
            transformer_names = [f"{transformer_name}_{index}" for index in range(feature_count)]
        collected_names.extend(list(transformer_names))
    return collected_names


def manual_feature_selection(
    model: object, threshold: str | float = "median"
) -> np.ndarray:
    """Отбирает индексы признаков линейной модели по модулю весов выше порога.
    Вход: обученная модель с coef_, threshold ('median' | 'mean' | квантиль 0..1). Выход: 1D-массив индексов.
    """
    absolute_coefficients = np.abs(model.coef_.flatten())
    if isinstance(threshold, str):
        aggregators = {"median": np.median, "mean": np.mean}
        if threshold not in aggregators:
            raise ValueError("Unknown string threshold. Use 'median' or 'mean'.")
        cutoff_value = aggregators[threshold](absolute_coefficients)
    else:
        cutoff_value = np.quantile(absolute_coefficients, threshold)
    return np.where(absolute_coefficients >= cutoff_value)[0]


class _BaseFeatureTransformer:
    """Базовый stateless-трансформер с sklearn-совместимым интерфейсом fit/transform."""

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: np.ndarray | None = None
    ) -> "_BaseFeatureTransformer":
        """Не обучает состояние и возвращает self.
        Вход: матрица признаков X, опционально y. Выход: self.
        """
        return self

    @staticmethod
    def _to_dataframe(features: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        """Гарантирует представление входных данных в виде DataFrame.
        Вход: DataFrame или ndarray. Выход: pandas.DataFrame.
        """
        return (
            features if isinstance(features, pd.DataFrame) else pd.DataFrame(features)
        )


class _GroupAggregateFeatures(_BaseFeatureTransformer):
    """Базовый трансформер для leak-free групповых агрегаций (fit строго на train)."""

    aggregation_method: str = ""
    feature_prefix: str = ""

    def __init__(self, pairs: Sequence[tuple[str, str]]):
        """Инициализирует пары (категория, числовой признак) и имена выходных фичей.
        Вход: pairs — список кортежей (category_column, continuous_column). Выход: None.
        """
        self.pairs = list(pairs)
        self.mappings_: list[dict] = []
        self.global_fallbacks_: list[float] = []
        self.feature_names_ = [
            f"{self.feature_prefix}_{cont}_by_{cat}" for cat, cont in self.pairs
        ]

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: np.ndarray | None = None
    ) -> "_GroupAggregateFeatures":
        """Вычисляет групповые статистики на обучающей выборке.
        Вход: матрица признаков X, опционально y. Выход: обученный self.
        """
        dataframe = self._to_dataframe(X)
        self.mappings_ = []
        self.global_fallbacks_ = []
        for category_column, continuous_column in self.pairs:
            grouped_values = getattr(
                dataframe.groupby(category_column)[continuous_column],
                self.aggregation_method,
            )()
            self.mappings_.append(grouped_values.to_dict())
            fallback_value = getattr(grouped_values, self.aggregation_method)()
            self.global_fallbacks_.append(
                0.0 if pd.isna(fallback_value) else float(fallback_value)
            )
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Подставляет обученные групповые статистики с fallback для новых категорий.
        Вход: матрица признаков X (N, D). Выход: ndarray формы (N, len(pairs)).
        """
        dataframe = self._to_dataframe(X)
        columns: list[np.ndarray] = []
        for pair_index, (category_column, _) in enumerate(self.pairs):
            mapped_series = dataframe[category_column].map(self.mappings_[pair_index])
            filled_values = (
                mapped_series.fillna(self.global_fallbacks_[pair_index])
                .to_numpy()
                .reshape(-1, 1)
            )
            columns.append(np.nan_to_num(filled_values, nan=0.0))
        return np.hstack(columns)


class GroupMeanFeatures(_GroupAggregateFeatures):
    """Групповое среднее числового признака по категории."""

    aggregation_method = "mean"
    feature_prefix = "mean"


class GroupMedianFeatures(_GroupAggregateFeatures):
    """Групповая медиана числового признака по категории."""

    aggregation_method = "median"
    feature_prefix = "median"


class GroupStdFeatures(_GroupAggregateFeatures):
    """Групповое стандартное отклонение числового признака по категории."""

    aggregation_method = "std"
    feature_prefix = "std"


class RatioFeatures(_BaseFeatureTransformer):
    """Генератор попарных отношений числовых признаков с защитой от деления на ноль."""

    def __init__(self, pairs: Sequence[tuple[str, str]]):
        """Сохраняет список пар (числитель, знаменатель) и формирует имена признаков.
        Вход: pairs — последовательность пар колонок. Выход: None.
        """
        self.pairs = list(pairs)
        self.feature_names_ = [
            f"ratio_{numerator}_{denominator}" for numerator, denominator in self.pairs
        ]

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Вычисляет отношения для каждой пары признаков.
        Вход: матрица признаков X (N, D). Выход: ndarray формы (N, len(pairs)) без NaN/Inf.
        """
        dataframe = self._to_dataframe(X)
        columns: list[np.ndarray] = []
        for numerator_column, denominator_column in self.pairs:
            numerator_values = dataframe[numerator_column].to_numpy()
            denominator_values = dataframe[denominator_column].to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio_values = np.where(
                    denominator_values != 0, numerator_values / denominator_values, 0.0
                )
            columns.append(
                np.nan_to_num(ratio_values, nan=0.0, posinf=0.0, neginf=0.0).reshape(
                    -1, 1
                )
            )
        return np.hstack(columns)


class DifferenceFeatures(_BaseFeatureTransformer):
    """Генератор попарных разностей (или абсолютных разностей) признаков."""

    def __init__(self, pairs: Sequence[tuple[str, str]], absolute: bool = False):
        """Сохраняет пары признаков и режим модуля разности.
        Вход: pairs — пары колонок, absolute — брать ли модуль разности. Выход: None.
        """
        self.pairs = list(pairs)
        self.absolute = absolute
        prefix = "absdiff" if absolute else "diff"
        self.feature_names_ = [
            f"{prefix}_{first}_{second}" for first, second in self.pairs
        ]

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Вычисляет разности для заданных пар колонок.
        Вход: матрица признаков X (N, D). Выход: ndarray формы (N, len(pairs)) без NaN/Inf.
        """
        dataframe = self._to_dataframe(X)
        columns: list[np.ndarray] = []
        for first_column, second_column in self.pairs:
            difference = (
                dataframe[first_column].to_numpy() - dataframe[second_column].to_numpy()
            )
            if self.absolute:
                difference = np.abs(difference)
            columns.append(
                np.nan_to_num(difference, nan=0.0, posinf=0.0, neginf=0.0).reshape(
                    -1, 1
                )
            )
        return np.hstack(columns)


class LogFeatures(_BaseFeatureTransformer):
    """Генератор логарифмических признаков log1p(max(value, 0))."""

    def __init__(self, cols: Sequence[str]):
        """Сохраняет список колонок для логарифмирования.
        Вход: cols — имена числовых колонок. Выход: None.
        """
        self.cols = list(cols)
        self.feature_names_ = [f"log_{column}" for column in self.cols]

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Применяет log1p к неотрицательным значениям выбранных колонок.
        Вход: матрица признаков X (N, D). Выход: ndarray формы (N, len(cols)).
        """
        dataframe = self._to_dataframe(X)
        columns = [
            np.nan_to_num(
                np.log1p(np.maximum(dataframe[column].to_numpy(), 0)), nan=0.0
            ).reshape(-1, 1)
            for column in self.cols
        ]
        return np.hstack(columns)


class SquareFeature(_BaseFeatureTransformer):
    """Генератор квадратов числовых признаков."""

    def __init__(self, cols: Sequence[str]):
        """Сохраняет список колонок для возведения в квадрат.
        Вход: cols — имена числовых колонок. Выход: None.
        """
        self.cols = list(cols)
        self.feature_names_ = [f"square_{column}" for column in self.cols]

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Возводит выбранные колонки в квадрат.
        Вход: матрица признаков X (N, D). Выход: ndarray формы (N, len(cols)) без NaN/Inf.
        """
        dataframe = self._to_dataframe(X)
        columns = [
            np.nan_to_num(
                dataframe[column].to_numpy() ** 2, nan=0.0, posinf=0.0, neginf=0.0
            ).reshape(-1, 1)
            for column in self.cols
        ]
        return np.hstack(columns)


class ProductFeature(_BaseFeatureTransformer):
    """Генератор попарных произведений признаков."""

    def __init__(self, pairs: Sequence[tuple[str, str]]):
        """Сохраняет пары колонок для перемножения.
        Вход: pairs — последовательность кортежей (first_column, second_column). Выход: None.
        """
        self.pairs = list(pairs)
        self.feature_names_ = [f"prod_{first}_{second}" for first, second in self.pairs]

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Вычисляет произведения для каждой пары колонок.
        Вход: матрица признаков X (N, D). Выход: ndarray формы (N, len(pairs)) без NaN/Inf.
        """
        dataframe = self._to_dataframe(X)
        columns = [
            np.nan_to_num(
                dataframe[first_column].to_numpy()
                * dataframe[second_column].to_numpy(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).reshape(-1, 1)
            for first_column, second_column in self.pairs
        ]
        return np.hstack(columns)
