# Dota Draft Prediction

**Можно ли предсказать победителя профессионального матча Dota 2 по драфту?**

Командный ML-проект бакалавриата ЦУ, осень 2026.

## Идея проекта

Предсказываем `radiant_win` (1 — победил Radiant, 0 — победил Dire) по пикам и банам героев. Затем проверяем, улучшают ли прогноз дополнительные признаки: статистика героев, синергия и, если источник содержит идентификаторы команд, форма команд.

Исходный источник данных из текущего ноутбука: [Kaggle — Dota 2 Pro League Matches 2023](https://www.kaggle.com/datasets/bwandowando/dota-2-pro-league-matches-2023).

## Как устроен проект

```text
dota-draft-prediction/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── data/
│   ├── raw/                 # локальные исходные файлы (не коммитить)
│   └── processed/           # подготовленные таблицы (не коммитить)
├── notebooks/
│   ├── 01_eda.ipynb         # исследование данных и графики
│   ├── 02_model_analysis.ipynb # сравнение моделей и метрик
│   ├── 03_anomaly_analysis.ipynb # Isolation Forest и анализ ошибок
│   └── 04_historical_experiment.ipynb # история, важность признаков и ансамбли
├── src/dota_draft/
│   ├── data/                # загрузка и preprocessing
│   ├── features/            # признаки драфта, статистика, синергия, форма
│   ├── validation/          # временное разделение
│   ├── models/              # Logistic Regression, Random Forest, CatBoost
│   ├── evaluation/          # метрики и таблицы предсказаний
│   └── anomaly/             # Isolation Forest
├── scripts/                 # запуск повторяемых задач из терминала
├── configs/                 # настройки экспериментов
├── reports/                 # отчёты, графики и метрики
├── artifacts/models/        # сохранённые модели (не коммитить)
└── tests/                   # быстрые проверки функций
```

## Быстрый старт локально

Для полного эксперимента проверена установка с Python 3.12. На macOS для LightGBM и XGBoost может понадобиться `brew install libomp`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate         # Windows
pip install -r requirements.txt
pip install -e .
```

Подготовить данные из Kaggle через KaggleHub:

```bash
python scripts/prepare_data.py
```

Скрипт скачивает датасет `bwandowando/dota-2-pro-league-matches-2023`, читает `main_metadata.csv` и `picks_bans.csv`, проверяет драфты и сохраняет подготовленный датасет в `data/processed/dota2_drafts_ml.parquet`. Ноутбук `01_eda.ipynb` дополнительно сохраняет промежуточные `matches.parquet`, `picks.parquet` и `bans.parquet` для Feature Engineering.

Для скачивания может понадобиться авторизация Kaggle. Kaggle API token не добавляйте в репозиторий.

Запустить сравнение базовых моделей:

```bash
python scripts/compare_models.py
```

По умолчанию модели обучаются на Train и оцениваются на Validation. Итоговые метрики сохраняются в `reports/metrics/model_comparison_validation.csv`.

Запустить анализ аномалий:

```bash
python scripts/run_anomaly.py
```

## Эксперимент с историческими признаками

```bash
python scripts/run_historical_experiment.py --data-dir data/raw
```

`--data-dir` указывает на каталог с распакованными файлами `main_metadata.csv`, `picks_bans.csv`, `teams.csv` и `players.csv`. Файлы могут лежать в подпапках. При запуске без этого аргумента KaggleHub загружает версию 257, использованную в Colab. Архив занимал около 8,6 ГБ, распакованный набор — около 48,5 ГБ.

После запуска матрицы признаков сохраняются в `data/processed/historical/`, а метрики, веса ансамбля и важность признаков — в `reports/metrics/historical/`. Откройте `notebooks/04_historical_experiment.ipynb` для просмотра таблиц и графиков.

Скрипт сравнивает наборы признаков на Logistic Regression и CatBoost, отдельно запускает LightGBM на разреженной матрице и сравнивает четыре базовые модели с soft voting, weighted soft voting и stacking. Веса и метамодель обучаются на прогнозах трёх последовательных OOF-фолдов внутри Train. Train включает только матчи, закончившиеся до начала Validation. Итоговое сравнение в этом эксперименте выполняется на Validation.

## Работа в Google Colab

1. Откройте нужный ноутбук из `notebooks/` в Colab (можно загрузить его через GitHub).
2. В первой ячейке укажите URL своего репозитория и выполните `git clone`.
3. Установите зависимости и пакет:

```python
!git clone https://github.com/K1ng-Art4r/ML_project_dota2.git
%cd ML_project_dota2
!pip install -q -r requirements.txt
!pip install -q -e .
```

4. Данные скачиваются через KaggleHub. При необходимости настройте Kaggle credentials в Colab Secrets или загрузите `kaggle.json` в runtime (не коммитьте его).
5. В ноутбуках оставляем визуализации и экспериментальный анализ. Повторяемую логику импортируем из `src/dota_draft/`. Для деревьев есть `evaluation/interpretability.py`; SHAP можно установить отдельно через `pip install ".[interpretability]"`.

Если вы открываете ноутбук из уже смонтированного Google Drive, сначала перейдите в папку репозитория или добавьте `src/` в `sys.path`.

## Валидация и метрики

Используется хронологическое разбиение 70% / 15% / 15%:

- **Train** — обучение;
- **Validation** — выбор модели и гиперпараметров;
- **Test** — финальная оценка выбранного решения.

Основные метрики: ROC-AUC и Log Loss. Accuracy при пороге 0.5 выводится дополнительно.

**Важно:** в текущем командном ноутбуке тестовая выборка уже использовалась для сравнения нескольких вариантов baseline. Поэтому на этапе подбора гиперпараметров ориентируйтесь только на Validation. Test не используйте для выбора признаков и параметров; при описании итогового результата честно укажите, что тестовая выборка уже просматривалась на предыдущем этапе.

В эксперименте с историей команды, игрока и героя результат предыдущего матча учитывается только после его завершения и строго до старта прогнозируемого матча.

## Базовый пайплайн и дополнительные эксперименты

- Исходный baseline — Logistic Regression на multi-hot признаках пиков и банов со значениями `-1 / 0 / +1`.
- В качестве простой контрольной модели используется `DummyClassifier(strategy="prior")`.
- В текущем ноутбуке признаки драфта строились для всей таблицы. Для новых экспериментов рекомендуется обучать генератор признаков на Train и одинаково применять его к Validation/Test; не использовать будущие исходы при создании исторических признаков.
- Функции `historical_hero_features`, `historical_synergy_features` и `historical_team_form` доступны в `src/dota_draft/features/`; их можно объединить с основной таблицей через `merge_match_features`. Форма команд реализована с проверкой наличия `radiant_team_id` и `dire_team_id`. Пайплайн с историческими признаками сопоставляет идентификаторы из `main_metadata.csv` и `teams.csv`.
- Определение позиций героев пока не реализовано: в текущих файлах есть порядок драфта, но он не равен игровой позиции героя.
- Isolation Forest используется для оценки необычности драфта, а не для предсказания победителя.

## Командная работа

- **Женя:** модели, подбор гиперпараметров, validation, сравнение моделей.
- **Игорь:** данные и Feature Engineering.
- **Веня:** аномалии, анализ ошибок, визуализация и интерпретация.

Работайте в отдельных ветках и объединяйте изменения через Pull Request. Не редактируйте одновременно один и тот же Colab-ноутбук.

## Тесты

```bash
pytest -q
```
