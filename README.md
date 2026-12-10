# Lemon Cars Detection: Custom ML Algorithms vs Gradient Boosting

End-to-end решение задачи бинарной классификации проблемных («лимонных») автомобилей (`IsBadBuy`) на датасете аукционных покупок **Don't Get Kicked!** (72 983 записи, 34 признака) с соблюдением строгой временной валидации по дате покупки `PurchDate` (33% train / 33% valid / 33% test) и профилактикой утечек данных.

Проект объединяет три направления:
1. **Классические алгоритмы с нуля на чистом NumPy** (линейные, метрические, вероятностные модели, решающие деревья, ансамбли и двуслойный перцептрон с ручным Backpropagation) с верификацией против `scikit-learn`.
2. **Feature Engineering и отбор признаков** (нелинейные преобразования, групповые агрегации `mean`/`median`/`std`, отбор по перцентилям весов и оптимизация регуляризации через Optuna).
3. **Продакшн-градиентные бустинги** (`CatBoost`, `LightGBM`, `XGBoost` в режимах `hist` и `dart`) со сравнением разреженного кодирования (`OHE + CountEncoder`) и нативной обработки категориальных признаков.

---

## Основные результаты

### 1. Сравнение семейств моделей на отложенном тесте (`PurchDate`)

| Семейство / Подход | Модель | Кодирование признаков | Test Gini | Ключевой инженерный вывод |
| :--- | :--- | :--- | :---: | :--- |
| Линейный бейзлайн | `LogisticRegression` (`sklearn`) | `OHE` + `CountEncoder` | 0.455 | Базовый ориентир без генерации взаимодействий |
| Линейный бейзлайн (NumPy) | `LogisticRegression` (mini-batch SGD) | `OHE` + `CountEncoder` | — | Ручная оптимизация бинарной кросс-энтропии; верификация против `sklearn` |
| Метрический / Вероятностный (NumPy) | `KNN` / `GaussianNB` | `OHE` + `CountEncoder` | — | Совпадение метрик со `sklearn` на валидации (`0.2987` / `0.3643` Gini) |
| Нейросети (NumPy vs sklearn) | `MLP` (`tanh` + SGD, Early Stopping) | `OHE` + `CountEncoder` | — | Ручной Backprop; превосходит `sklearn.MLPClassifier` на валидации (`0.4729` vs `0.4639`) |
| Одиночное дерево (NumPy) | `DecisionTreeClassifier` (`max_bins=150`) | `OHE` + `CountEncoder` | 0.464 | Квантильные пороги снижают переобучение на временном дрейфе (`sklearn` DT: `0.447`) |
| Ансамбли деревьев (NumPy) | `RandomForest` / `ExtraTrees` / `GBDT` | `OHE` + `CountEncoder` | 0.482 – 0.489 | Стабильный прирост за счёт бэггинга, случайных порогов и бустинга на остатках BCE |
| Градиентный бустинг | `LightGBM` / `XGBoost` (`hist`, `dart`) | `OHE` + `CountEncoder` | 0.493 – 0.499 | Устойчивы к разреженным признакам при L1/L2-регуляризации и `subsample` |
| **Лидер по ранжированию** | **`CatBoostClassifier` (tuned)** | **Нативные `category` (raw)** | **0.504** | **Прирост +8.6% к одиночному дереву (`0.464 -> 0.504`) за счёт нативной обработки категорий** |

### 2. Эффект Feature Engineering и отбора признаков (финальный линейный пайплайн)

| Метрика (Hold-out Test) | Baseline (`LogisticRegression`) | Final Pipeline (`FE` + отбор по 97-му перцентилю + `L1`) | Изменение |
| :--- | :---: | :---: | :---: |
| **Test Gini** ($2 \cdot \text{ROC-AUC} - 1$) | 0.455 | **0.500** | **+10.0%** |
| **PR-AUC** (Average Precision) | 0.169 | **0.451** | **+167.0%** |
| **Precision** | — | **0.817** | **+31%** (минимизация выкупа проблемных авто) |

---

## Ключевые инженерные решения

* **Валидация без утечек (`src/preprocessing.py`, `src/pipelines.py`):**
  * Хронологический сплит по `PurchDate` (`train.PurchDate < valid.PurchDate < test.PurchDate`).
  * Временной сдвиг `days_since_start` считается строго относительно минимальной даты обучающей выборки (`base_date = train_df['PurchDate'].min()`).
  * Категории с числом уникальных значений $\\le 30$ кодируются через `OneHotEncoder(handle_unknown='ignore')`, высококардинальные (`Model`, `SubModel`, `BYRNO`, `VNZIP1`) — через `CountEncoder`, а для бустингов неизвестные категории `val`/`test` переводятся в `'missing'`.
* **Алгоритмы с нуля на чистом NumPy:**
  * `src/linear_models.py`: `LogisticRegression` (mini-batch SGD), `GaussianNB` (log-sum-exp стабилизация), `KNN` (батчевый расчёт евклидовых расстояний).
  * `src/tree_ensembles.py`: `DecisionTreeClassifier` / `DecisionTreeRegressor` с квантильными порогами (`max_bins`) и итеративным построением на `deque`, `RandomForestClassifier` (параллельное обучение через `joblib`), `ExtraTreesClassifier`, `GBDTClassifier` (антиградиент бинарной кросс-энтропии, `staged_score`).
  * `src/neural_net.py`: двуслойный `MLP` с инициализацией Xavier/He, поддержкой активаций `sigmoid`, `relu`, `cos`, `tanh`, `elu`, оптимизаторами `SGD` и `Adam`, ручным выводом градиентов `_backward` и `Early Stopping` с восстановлением лучших весов.
* **Ручные метрики (`src/metrics.py`):** реализация `ROC-AUC` через сумму рангов Манна-Уитни, `Gini`, `Precision`, `Recall`, `F1`, `F-beta` и `PR-AUC` по ступенчатой PR-кривой.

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
git clone [https://github.com/VadimGushchin/lemon-cars-tabular-ml.git](https://github.com/VadimGushchin/lemon-cars-tabular-ml.git)
cd lemon-cars-tabular-ml
pip install -r requirements.txt

```


2. Поместите файл `training.csv` из соревнования Kaggle [Don't Get Kicked!](https://www.google.com/search?q=https%3A%2F%2Fwww.kaggle.com%2Fc%2FDontGetKicked) в директорию `data/training.csv`.
3. Запустите ноутбуки в `notebooks/` последовательно (`01` $\rightarrow$ `02` $\rightarrow$ `03`) или импортируйте компоненты напрямую из пакета `src`:
```python
from src import CatBoostClassifier  # или кастомные модели:
from src import GBDTClassifier, MLP, build_ohe_count_pipeline, evaluate_splits


* на странице `[github.com/VadimGushchin/lemon-cars-tabular-ml](https://github.com/VadimGushchin/lemon-cars-tabular-ml)` корректно отображаются оба графика (`assets/pr_roc_curves.png` и `assets/train_valid_test_gini.png`) и формулы.
