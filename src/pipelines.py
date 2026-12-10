"""Фабрики sklearn-пайплайнов препроцессинга и генерации табличных признаков без утечек."""


import pandas as pd
from category_encoders import CountEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import (
    DifferenceFeatures,
    GroupMeanFeatures,
    GroupMedianFeatures,
    GroupStdFeatures,
    LogFeatures,
    ProductFeature,
    RatioFeatures,
    SquareFeature,
    collect_feature_names,
    generate_diff_pairs,
    generate_product_pairs,
    get_price_cols,
)

DEFAULT_RATIO_PAIRS: tuple[tuple[str, str], ...] = (
    ("VehBCost", "VehOdo"),
    ("MMRCurrentRetailAveragePrice", "MMRAcquisitionRetailAveragePrice"),
    ("MMRCurrentAuctionAveragePrice", "MMRAcquisitionAuctionAveragePrice"),
)
DEFAULT_GROUP_PAIRS: tuple[tuple[str, str], ...] = (
    ("Make", "VehBCost"),
    ("Model", "VehOdo"),
)
DEFAULT_LOG_COLUMNS: tuple[str, ...] = ("VehOdo", "VehBCost", "WarrantyCost", "days_since_start")


def split_feature_columns(
    train_features: pd.DataFrame,
    cardinality_threshold: int = 30,
) -> tuple[list[str], list[str], list[str]]:
    """Разделяет признаки на низкокардинальные, высококардинальные и числовые по train.
    Вход: train_features, порог уникальных значений cardinality_threshold. Выход: (low_card, high_card, num_cols).
    """
    categorical_columns = train_features.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_columns = train_features.select_dtypes(include=["int64", "int32", "float64", "float32"]).columns.tolist()
    unique_counts = train_features[categorical_columns].nunique()
    high_cardinality_columns = unique_counts[unique_counts > cardinality_threshold].index.tolist()
    low_cardinality_columns = unique_counts[unique_counts <= cardinality_threshold].index.tolist()
    return low_cardinality_columns, high_cardinality_columns, numeric_columns


def build_ohe_count_preprocessor(
    train_features: pd.DataFrame,
    cardinality_threshold: int = 30,
) -> ColumnTransformer:
    """Создаёт ColumnTransformer: OneHotEncoder (<= threshold), CountEncoder (> threshold), SimpleImputer(median).
    Вход: train_features, cardinality_threshold. Выход: необученный ColumnTransformer.
    """
    low_cardinality_columns, high_cardinality_columns, numeric_columns = split_feature_columns(
        train_features, cardinality_threshold=cardinality_threshold
    )
    return ColumnTransformer(
        transformers=[
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False), low_cardinality_columns),
            ("count", CountEncoder(handle_unknown="value", normalize=False, min_group_size=None), high_cardinality_columns),
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_columns),
        ],
        remainder="passthrough",
    )


def build_ohe_count_pipeline(
    train_features: pd.DataFrame,
    cardinality_threshold: int = 30,
) -> Pipeline:
    """Собирает базовый пайплайн табличного кодирования и стандартизации для линейных моделей, деревьев и MLP.
    Вход: train_features, cardinality_threshold. Выход: sklearn.pipeline.Pipeline.
    """
    preprocessor = build_ohe_count_preprocessor(train_features, cardinality_threshold=cardinality_threshold)
    return Pipeline([("preprocessor", preprocessor), ("scaler", StandardScaler())])


def build_raw_cat_datasets(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    fill_value: str = "missing",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Готовит выборки с нативными категориальными колонками (dtype='category') для CatBoost / LightGBM без утечек.
    Вход: X_train, X_val, X_test, fill_value. Выход: (X_train_proc, X_val_proc, X_test_proc, cat_cols).
    """
    categorical_columns = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_columns = X_train.select_dtypes(include=["int64", "int32", "float64", "float32"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_columns),
            ("cat", SimpleImputer(strategy="constant", fill_value=fill_value), categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    output_columns = list(numeric_columns) + list(categorical_columns)
    processed_train = pd.DataFrame(preprocessor.fit_transform(X_train), columns=output_columns, index=X_train.index)
    processed_val = pd.DataFrame(preprocessor.transform(X_val), columns=output_columns, index=X_val.index)
    processed_test = pd.DataFrame(preprocessor.transform(X_test), columns=output_columns, index=X_test.index)

    for column in categorical_columns:
        known_categories = set(processed_train[column].astype(str).unique())
        for split_frame in (processed_train, processed_val, processed_test):
            split_frame[column] = split_frame[column].astype(str)
        processed_val.loc[~processed_val[column].isin(known_categories), column] = fill_value
        processed_test.loc[~processed_test[column].isin(known_categories), column] = fill_value

    for split_frame in (processed_train, processed_val, processed_test):
        for column in numeric_columns:
            split_frame[column] = split_frame[column].astype(float)
        for column in categorical_columns:
            split_frame[column] = split_frame[column].astype("category")

    return processed_train, processed_val, processed_test, categorical_columns


def build_fe_pipeline(
    train_features: pd.DataFrame,
    cardinality_threshold: int = 30,
    ordered_diffs: bool = False,
) -> tuple[Pipeline, list[str]]:
    """Собирает расширенный FE-пайплайн (базовое кодирование + отношения, разности, логи, квадраты, произведения, группы).
    Вход: train_features, cardinality_threshold, ordered_diffs. Выход: (sklearn.pipeline.Pipeline, список имён признаков).
    """
    base_preprocessor = build_ohe_count_preprocessor(train_features, cardinality_threshold=cardinality_threshold)
    price_columns = get_price_cols(train_features)
    difference_pairs = generate_diff_pairs(price_columns, ordered=ordered_diffs)
    product_pairs = generate_product_pairs(train_features)

    feature_union = FeatureUnion(
        transformer_list=[
            ("main", base_preprocessor),
            ("ratios", RatioFeatures(DEFAULT_RATIO_PAIRS)),
            ("group_means", GroupMeanFeatures(DEFAULT_GROUP_PAIRS)),
            ("diffs", DifferenceFeatures(difference_pairs, absolute=False)),
            ("abs_diffs", DifferenceFeatures(difference_pairs, absolute=True)),
            ("logs", LogFeatures(DEFAULT_LOG_COLUMNS)),
            ("squares", SquareFeature(price_columns)),
            ("products", ProductFeature(product_pairs)),
            ("group_medians", GroupMedianFeatures(DEFAULT_GROUP_PAIRS)),
            ("group_stds", GroupStdFeatures(DEFAULT_GROUP_PAIRS)),
        ]
    )

    feature_names = collect_feature_names(feature_union, train_features)
    feature_union.feature_names_ = feature_names

    full_pipeline = Pipeline(
        [
            ("features", feature_union),
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
        ]
    )
    return full_pipeline, feature_names
