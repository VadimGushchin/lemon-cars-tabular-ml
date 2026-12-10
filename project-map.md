# Project Map: `lemon-cars-tabular-ml`

**Дата актуализации:** 2026-12-10 | **Статус:** актуально, все модули `src/`, ноутбуки `notebooks/` и графики `assets/` собраны и проверены.

## Дерево директорий

```text
lemon-cars-tabular-ml/
├── README.md
├── project-map.md
├── requirements.txt
├── .gitignore
├── assets/
│   ├── pr_roc_curves.png
│   └── train_valid_test_gini.png
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── linear_models.py
│   ├── tree_ensembles.py
│   ├── neural_net.py
│   ├── metrics.py
│   └── pipelines.py
└── notebooks/
    ├── 01_eda_and_linear_baselines.ipynb
    ├── 02_trees_and_gradient_boosting.ipynb
    └── 03_mlp_from_scratch_vs_sklearn.ipynb
```

## Карта модулей (`src/`)

| Путь к файлу | Назначение (1 строка) | Ключевые публичные классы / функции | Основные зависимости |
| :--- | :--- | :--- | :--- |
| `src/__init__.py` | Пакетный фасад и публичные реэкспорты (46 символов) | `__all__` (все модели, трансформеры, метрики и фабрики пайплайнов) | `src.*` |
| `src/preprocessing.py` | Временные сплиты по `PurchDate`, календарные и FE-трансформеры без утечек | `train_val_test_data_split`, `clean_model_from_sub_and_trim`, `add_datetime_features`, `add_days_since_start`, `add_cyclic_month`, `preprocess_split`, `get_price_cols`, `generate_diff_pairs`, `generate_product_pairs`, `collect_feature_names`, `manual_feature_selection`, `RatioFeatures`, `GroupMeanFeatures`, `GroupStdFeatures`, `DifferenceFeatures`, `LogFeatures`, `SquareFeature`, `ProductFeature`, `GroupMedianFeatures` | `numpy`, `pandas` |
| `src/linear_models.py` | Кастомные линейные, вероятностные и метрические классификаторы на NumPy | `BaseClassifier`, `LogisticRegression`, `GaussianNB`, `KNN` | `numpy` |
| `src/tree_ensembles.py` | Кастомные деревья решений с квантильными порогами и ансамбли на NumPy | `Node`, `DecisionTree`, `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, `ExtraTreesClassifier`, `GBDTClassifier` | `numpy`, `joblib` |
| `src/neural_net.py` | Двуслойный перцептрон на NumPy с Backpropagation, SGD/Adam и Early Stopping | `RANDOM_SEED`, `MLP` | `numpy`, `sklearn.metrics` |
| `src/metrics.py` | Ручные метрики классификации и оценка моделей на сплитах | `gini_score`, `roc_auc_manual`, `precision_score_manual`, `recall_score_manual`, `f1_score_manual`, `fbeta_score_manual`, `average_precision_score_manual`, `evaluate_single_split`, `evaluate_splits` | `numpy`, `sklearn.metrics` |
| `src/pipelines.py` | Фабрики sklearn-пайплайнов кодирования и генерации признаков | `split_feature_columns`, `build_ohe_count_preprocessor`, `build_ohe_count_pipeline`, `build_raw_cat_datasets`, `build_fe_pipeline` | `pandas`, `scikit-learn`, `category_encoders`, `src.preprocessing` |

## Карта экспериментов (`notebooks/`)

| Ноутбук | Назначение | Используемые модули `src/` | Выходные артефакты |
| :--- | :--- | :--- | :--- |
| `notebooks/01_eda_and_linear_baselines.ipynb` | Хронологический сплит, сравнение `LogisticRegression`/`KNN`/`GaussianNB` (`NumPy` vs `sklearn`), верификация ручных метрик, FE + отбор по 97-му перцентилю + Optuna L1 | `src.preprocessing`, `src.linear_models`, `src.metrics`, `src.pipelines` | `assets/pr_roc_curves.png` |
| `notebooks/02_trees_and_gradient_boosting.ipynb` | Сравнение `DecisionTree` (`bins=150`), `RandomForest`, `ExtraTrees`, `GBDT` с `XGBoost` (`hist`/`dart`), `LightGBM` и `CatBoost` (`OHE+Count` vs `raw` категории), анализ переобучения | `src.preprocessing`, `src.tree_ensembles`, `src.metrics`, `src.pipelines` | `assets/train_valid_test_gini.png` |
| `notebooks/03_mlp_from_scratch_vs_sklearn.ipynb` | Обучение `MLP` на NumPy (`tanh` + `SGD` и `relu` + `Adam` с Early Stopping) и верификация против `sklearn.MLPClassifier` на `Train`/`Val`/`Test` | `src.preprocessing`, `src.neural_net`, `src.metrics`, `src.pipelines` | Таблица метрик на 3 сплитах |

## Точки расширения (после отправки CV)

* **REST API (`app.py`):** оборачивание обученного пайплайна (`CatBoostClassifier` на `raw`-категориях или L1-пайплайна из `src/pipelines.py`) в FastAPI + Pydantic (`POST /predict`).
* **Контейнеризация и тесты:** `Dockerfile` (`python:3.10-slim`) + `tests/test_pipeline.py` (`pytest`) поверх фасада `src/__init__.py`.
