# Lemon Cars Detection: Custom ML Algorithms vs Gradient Boosting

End-to-end решение задачи бинарной классификации проблемных («лимонных») автомобилей (`IsBadBuy`) на датасете аукционных покупок **Don't Get Kicked!** (72 983 записи, 33 исходных признака, доля целевого класса `12.30%`) со строгой хронологической валидацией по дате покупки `PurchDate` (train / valid / test без пересечения дат) и профилактикой утечек данных.

Проект объединяет три направления:
1. **Классические алгоритмы с нуля на чистом NumPy** (линейные, метрические, вероятностные модели, решающие деревья, ансамбли и двуслойный перцептрон с ручным Backpropagation) с верификацией против `scikit-learn`.
2. **Feature Engineering и отбор признаков** (попарные отношения и разности цен, групповые агрегации `mean`/`median`/`std`, циклические временные признаки, отбор по 97-му перцентилю весов и подбор L1-регуляризации через Optuna).
3. **Градиентные бустинги** (`XGBoost` в режимах `hist` и `dart`, `LightGBM`, `CatBoost`) со сравнением разреженного кодирования (`OHE + CountEncoder`) и нативной обработки категориальных признаков.

---

## Основные результаты

### 1. Сравнение семейств моделей на отложенном тесте (`PurchDate`)

| Семейство / Подход | Модель | Кодирование признаков | Val Gini | Test Gini | Ключевой инженерный вывод |
| :--- | :--- | :--- | :---: | :---: | :--- |
| Линейный бейзлайн | `LogisticRegression` (`sklearn`) | `OHE` + `CountEncoder` | 0.4588 | 0.3137 | Сильная просадка на 3-м периоде из-за экстраполяции монотонного тренда `days_since_start` |
| Линейный бейзлайн (NumPy) | `LogisticRegression` (mini-batch SGD) | `OHE` + `CountEncoder` | 0.3167 | 0.2993 | Фиксированный `lr=0.01` без затухания на 107 признаках; ручные метрики верифицированы против `sklearn` |
| Метрический / Вероятностный | `KNN` / `GaussianNB` (NumPy) | `OHE` + `CountEncoder` | 0.2939 / 0.3777 | 0.1722 / 0.2144 | Полное совпадение предсказаний со `sklearn` на валидации (`0.2939` и `0.3778` Gini) |
| Нейросети (NumPy vs sklearn) | `MLP` (`tanh` + SGD, Early Stopping) | `OHE` + `CountEncoder` | **0.4729** | **0.3367** | Ручной Backprop; превосходит `sklearn.MLPClassifier` (`Val: 0.4639`, `Test: 0.3322`, `PR-AUC: 0.3009` vs `0.2129`) |
| Одиночное дерево (NumPy) | `DecisionTreeClassifier` (`max_bins=150`) | `OHE` + `CountEncoder` | 0.4458 | 0.4612 | Квантильные пороги снижают переобучение на временном дрейфе относительно `sklearn` DT (`Test Gini: 0.4474`) |
| Ансамбли деревьев (NumPy) | `RandomForest` / `ExtraTrees` / `GBDT` | `OHE` + `CountEncoder` | 0.4666 – 0.4797 | 0.4807 – 0.4853 | Деревья отсекают пороги на границе `train`, поэтому не экстраполируют временной сдвиг |
| Градиентный бустинг (raw) | `CatBoost` / `LightGBM` (raw) | Нативные `category` | 0.4690 / 0.4579 | 0.4764 / 0.4649 | Высокая точность положительного класса у `CatBoost (raw)` (`Precision = 0.8506`, `PR-AUC = 0.4462`) |
| **Лидер по ранжированию** | **`XGBoost` (`hist` / `DART`)** | **`OHE` + `CountEncoder`** | **0.4854** | **0.4936** | **Прирост +10.3% к одиночному дереву `sklearn` (`0.4474 -> 0.4936`); устойчив к временному дрейфу** |

### 2. Эффект Feature Engineering и отбора признаков (линейный пайплайн)

| Метрика (Hold-out Test) | Baseline (`LogisticRegression`) | Final Pipeline (`FE` + отбор по 97-му перцентилю + `L1`) | Изменение |
| :--- | :---: | :---: | :---: |
| **Test Gini** ($2 \cdot \text{ROC-AUC} - 1$) | 0.3137 | **0.4293** | **+36.9%** |
| **PR-AUC** (Average Precision) | 0.1707 | **0.4286** | **+151.1%** |
| **Precision** | 0.2119 | **0.8282** | **+290.8%** (минимизация выкупа проблемных авто) |
| **F1-score** | 0.2459 | **0.3787** | **+54.0%** |

---

## Ключевые инженерные решения и ML-инсайты

* **Устойчивость к временному дрейфу (Out-of-Time `PurchDate`):**
  * В данных присутствует монотонный временной признак `days_since_start`. На хронологическом сплите (train $\rightarrow$ valid $\rightarrow$ test) линейные модели и MLP экстраполируют линейный тренд за пределы обучающего диапазона (падение `Val -> Test` с `0.4588` до `0.3137` у `LogReg` и с `0.4729` до `0.3367` у `MLP`).
  * Древесные ансамбли (`XGBoost`, `LightGBM`, `RandomForest`, `GBDT`) делают пороговые разбиения на границе `train` и сохраняют высокое качество ранжирования на будущем периоде (`0.481–0.494` Test Gini).
* **Валидация без утечек (`src/preprocessing.py`, `src/pipelines.py`):**
  * Строгий хронологический сплит по уникальным датам покупки (`train.PurchDate < valid.PurchDate < test.PurchDate`: `23 322 / 23 918 / 25 743` записей).
  * Сдвиг `days_since_start` считается строго относительно минимальной даты `train` (`base_date = train_df['PurchDate'].min()`).
  * Категории с числом уникальных значений $\le 30$ кодируются через `OneHotEncoder(handle_unknown='ignore')`, высококардинальные (`Model`, `SubModel`, `BYRNO`, `VNZIP1`) — через `CountEncoder`, а для бустингов неизвестные категории `val`/`test` переводятся в `'missing'`.
* **Отбор признаков по 97-му перцентилю (`manual_feature_selection`):**
  * Генерация 289 признаков в `FeatureUnion` без отбора снижает `Val Gini` линейной модели до `0.2902` из-за мультиколлинеарности; отбор топ-9 признаков по модулю весов возвращает `Val Gini` к `0.4344` и радикально поднимает `Test Precision` до `0.8282`.
* **Алгоритмы с нуля на чистом NumPy:**
  * `src/linear_models.py`: `LogisticRegression` (mini-batch SGD), `GaussianNB` (log-sum-exp стабилизация), `KNN` (батчевый расчёт евклидовых расстояний).
  * `src/tree_ensembles.py`: `DecisionTreeClassifier` / `DecisionTreeRegressor` с квантильными порогами (`max_bins`) и итеративным построением на `deque`, `RandomForestClassifier` (параллельное обучение через `joblib`), `ExtraTreesClassifier`, `GBDTClassifier` (антиградиент бинарной кросс-энтропии, `staged_score`).
  * `src/neural_net.py`: двуслойный `MLP` с инициализацией Xavier/He, поддержкой активаций `sigmoid`, `relu`, `cos`, `tanh`, `elu`, оптимизаторами `SGD` и `Adam`, ручным выводом градиентов `_backward` и `Early Stopping` с восстановлением лучших весов.
* **Ручные метрики (`src/metrics.py`):** реализация `ROC-AUC` через сумму рангов Манна-Уитни (совпадение со `sklearn` до 6-го знака: `0.729393`), `Gini`, `Precision`, `Recall`, `F1`, `F-beta` и `PR-AUC` по ступенчатой PR-кривой.

---

## Визуализации и контроль переобучения

### PR- и ROC-кривые финального пайплайна на отложенном тесте
![PR and ROC Curves](assets/pr_roc_curves.png)

### Сравнение Train / Valid / Test Gini по семействам моделей
![Train Valid Test Gini](assets/train_valid_test_gini.png)

---

## Архитектура репозитория

Полная навигационная карта модулей, классов и зависимостей доступна в [`project-map.md`](project-map.md).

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
│   ├── preprocessing.py      # Хронологические сплиты, календарные и FE-трансформеры без утечек
│   ├── linear_models.py      # LogisticRegression, GaussianNB, KNN на NumPy
│   ├── tree_ensembles.py     # DecisionTree, RandomForest, ExtraTrees, GBDT на NumPy
│   ├── neural_net.py         # Двуслойный MLP с ручным Backpropagation, SGD/Adam и Early Stopping
│   ├── metrics.py            # Ручные метрики классификации и оценка на сплитах
│   └── pipelines.py          # Фабрики sklearn-пайплайнов (OHE+Count, raw_cat, FeatureUnion)
└── notebooks/
    ├── 01_eda_and_linear_baselines.ipynb
    ├── 02_trees_and_gradient_boosting.ipynb
    └── 03_mlp_from_scratch_vs_sklearn.ipynb
```

---

## Быстрый старт

1. Клонируйте репозиторий и установите зависимости:
   ```bash
   git clone https://github.com/VadimGushchin/lemon-cars-tabular-ml.git
   cd lemon-cars-tabular-ml
   pip install -r requirements.txt
   ```
2. Поместите файл `training.csv` из соревнования Kaggle [Don't Get Kicked!](https://www.kaggle.com/c/DontGetKicked) в директорию `data/training.csv`.
3. Запустите ноутбуки в `notebooks/` последовательно (`01` $\rightarrow$ `02` $\rightarrow$ `03`) или импортируйте компоненты напрямую из пакета `src`:
   ```python
   from src import GBDTClassifier, MLP, build_ohe_count_pipeline, evaluate_splits
   ```
