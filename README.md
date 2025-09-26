# Дмитриев А., Руслан И.

Комплексный проект машинного обучения для предсказания оттока клиентов банка с применением лучших практик разработки ML-систем.

## 📋 Описание проекта

Этот проект представляет собой end-to-end ML пайплайн для анализа и предсказания оттока клиентов банка. Проект включает в себя полный цикл разработки: от загрузки данных до оценки моделей, с применением современных практик разработки программного обеспечения.

### Основные особенности

- 🔄 **Автоматизированный ML пайплайн** - полная автоматизация всех этапов
- 📊 **Обработка дисбаланса классов** - использование техник under/over-sampling
- 🧪 **Множественные модели** - сравнение 10+ алгоритмов машинного обучения
- ⚙️ **Оптимизация гиперпараметров** - GridSearchCV и RandomizedSearchCV
- 🔍 **Качество кода** - линтинг, форматирование, тестирование
- 📈 **Подробная отчетность** - метрики, визуализации, отчеты

## 🗂 Структура проекта

```
vvnod-project-1/
├── src/                          # Исходный код
│   ├── __init__.py              # Инициализация пакета
│   ├── data_loader.py           # Загрузка данных из Kaggle
│   ├── preprocessor.py          # Предобработка и feature engineering
│   ├── balancer.py              # Балансировка классов
│   ├── model_trainer.py         # Обучение и оценка моделей
│   └── pipeline.py              # Главный ML пайплайн
├── tests/                       # Модульные тесты
│   ├── __init__.py
│   ├── test_data_loader.py
│   └── test_preprocessor.py
├── scripts/                     # Скрипты автоматизации
│   └── run_pipeline.py          # Главный скрипт запуска
├── data/                        # Директория для данных
├── models/                      # Сохраненные модели
├── experiments/                 # Результаты экспериментов
├── requirements.txt             # Зависимости Python
├── environment.yml              # Conda окружение
├── pyproject.toml              # Конфигурация инструментов
├── setup.cfg                   # Настройки линтеров и тестов
├── .gitignore                  # Git ignore правила
├── notebook.ipynb              # Оригинальный исследовательский ноутбук
└── README.md                   # Этот файл
```

### Установка

1. **Клонируйте репозиторий**
```bash
git clone <repository-url>
cd vvnod-project-1-main
```

2. **Создайте виртуальное окружение**

С помощью conda:
```bash
conda env create -f environment.yml
conda activate churn-analysis
```

Или с помощью pip:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# или
venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

### Запуск пайплайна

**Запуск с настройками по умолчанию:**
```bash
python scripts/run_pipeline.py
```

**Запуск с кастомным именем эксперимента:**
```bash
python scripts/run_pipeline.py --experiment-name my_experiment
```

**Создание шаблона конфигурации:**
```bash
python scripts/run_pipeline.py --create-config-template config.json
```

**Запуск с кастомной конфигурацией:**
```bash
python scripts/run_pipeline.py --config config.json
```

## 📚 Описание модулей

### `data_loader.py`
Модуль для загрузки датасета из Kaggle и валидации данных.

**Основные функции:**
- Загрузка датасета "Churn Modelling" из Kaggle
- Кэширование данных локально
- Валидация структуры данных
- Получение метаинформации о датасете

### `preprocessor.py`
Модуль предобработки данных и feature engineering.

**Основные операции:**
- Удаление ненужных колонок (RowNumber, CustomerId, Surname)
- One-hot encoding для категориальных признаков (Geography, Gender)
- StandardScaler для числовых признаков
- Разделение на train/test выборки

### `balancer.py`
Модуль для работы с дисбалансом классов.

**Поддерживаемые методы:**
- Under-sampling (RandomUnderSampler)
- Over-sampling (RandomOverSampler, SMOTE)
- Комбинированный подход

### `model_trainer.py`
Модуль обучения и оценки моделей машинного обучения.

**Поддерживаемые алгоритмы:**
- K-Nearest Neighbors
- Multi-layer Perceptron
- Decision Tree
- Gaussian Naive Bayes
- Passive Aggressive Classifier
- Ridge Classifier
- Random Forest
- Bagging Classifier
- Support Vector Machine
- Logistic Regression

### `pipeline.py`
Главный модуль, объединяющий все компоненты в единый пайплайн.

## 🧪 Тестирование

Проект включает comprehensive набор модульных тестов.

**Запуск всех тестов:**
```bash
pytest tests/ -v
```

**Запуск с покрытием кода:**
```bash
pytest tests/ --cov=src --cov-report=html
```

**Запуск конкретного модуля тестов:**
```bash
pytest tests/test_data_loader.py -v
```

## 🔧 Инструменты качества кода

### Форматирование кода
```bash
# Форматирование с помощью black
black src/ tests/ scripts/

# Сортировка импортов
isort src/ tests/ scripts/
```

### Линтинг
```bash
# Проверка стиля кода
flake8 src/ tests/ scripts/

# Проверка типов (если установлен mypy)
mypy src/
```

### Запуск всех проверок качества
```bash
# Последовательно запустить все инструменты
black --check src/ tests/ scripts/
isort --check-only src/ tests/ scripts/
flake8 src/ tests/ scripts/
pytest tests/ --cov=src
```

### Обработка дисбаланса классов

Датасет имеет дисбаланс классов (~20% оттока). Применяются следующие техники:

1. **Under-sampling**: Уменьшение мажоритарного класса (ratio=0.4)
2. **Over-sampling**: Увеличение миноритарного класса до баланса 1:1
3. **Комбинированный подход**: Последовательное применение обеих техник

### Оптимизация гиперпараметров

Используется RandomizedSearchCV для оптимизации гиперпараметров с cross-validation (5-fold).

## Структура экспериментов

После запуска пайплайна создается следующая структура:

```
experiments/
└── churn_experiment_YYYYMMDD_HHMMSS/
    ├── artifacts/
    │   ├── config.json              # Конфигурация эксперимента
    │   ├── results.json             # Результаты всех моделей
    │   ├── models/                  # Сохраненные модели
    │   ├── preprocessor.pkl         # Препроцессор
    │   └── data_summary.json        # Сводка по данным
    ├── data/                        # Кэшированные данные
    └── reports/
        └── pipeline_report.md       # Подробный отчет
```

## Конфигурация

Пример файла конфигурации (`config.json`):

```json
{
  "data_loader": {
    "dataset_name": "shrutimechlearn/churn-modelling",
    "filename": "Churn_Modelling.csv",
    "force_download": false
  },
  "preprocessor": {
    "columns_to_drop": ["RowNumber", "CustomerId", "Surname"],
    "categorical_columns": ["Geography", "Gender"],
    "numerical_columns": ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"],
    "target_column": "Exited",
    "test_size": 0.2,
    "random_state": 42
  },
  "balancer": {
    "strategy": "combined",
    "under_sampling_ratio": 0.4,
    "over_sampling_ratio": 1.0,
    "use_smote": false,
    "random_state": 42
  },
  "model_trainer": {
    "optimize_hyperparameters": true,
    "search_type": "random",
    "cv_folds": 5,
    "n_iter": 50,
    "scoring": "f1"
  }
}
```

## 🐛 Troubleshooting

### Распространенные проблемы

1. **Ошибка загрузки данных из Kaggle**
   - Убедитесь в наличии интернет-соединения
   - Проверьте настройки Kaggle API

2. **Ошибки памяти при обучении моделей**
   - Уменьшите параметр `n_jobs` в конфигурации
   - Используйте `--no-optimization` для пропуска оптимизации гиперпараметров

3. **Падение тестов**
   - Убедитесь в установке всех зависимостей: `pip install -r requirements.txt`

## 📈 Дальнейшее развитие

### Возможные улучшения

1. **Дополнительные алгоритмы**:
   - XGBoost, LightGBM, CatBoost
   - Ensemble методы

2. **Feature Engineering**:
   - Создание новых признаков
   - Feature selection техники
   - Polynomial features

3. **Мониторинг моделей**:
   - MLflow для tracking экспериментов
   - Model drift detection
   - A/B тестирование

4. **Развертывание**:
   - REST API для предсказаний
   - Docker контейнеризация
   - CI/CD пайплайн

## Выводы

Проект демонстрирует применение лучших практик разработки ML-систем:

1. **Модульная архитектура** - код разбит на логические компоненты
2. **Тестируемость** - comprehensive набор unit тестов
3. **Качество кода** - использование линтеров и форматеров
4. **Воспроизводимость** - фиксация версий, random seeds
5. **Автоматизация** - полностью автоматизированный пайплайн
6. **Документация** - подробное описание всех компонентов

Лучшие результаты показывают ансамблевые методы (Random Forest) с применением техник балансировки классов. F1-score достигает 0.65-0.70 после оптимизации гиперпараметров.
