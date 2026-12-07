# Avito Demand Prediction — CatBoost

Пет-проект: по объявлению Авито предсказать `deal_probability` — долю
пользователей, которые откликнулись. Основная модель — **CatBoost** с
нативными категориальными признаками; отдельно проверяю, даёт ли текст
(`title`, `description`) прирост.

Обучаю в Kaggle/Colab, локально только инференс. Данные, SQL и тесты можно
запустить на своей машине.

## Данные

Соревнование: [Avito Demand Prediction](https://www.kaggle.com/competitions/avito-demand-prediction).

| Параметр | Значение |
| --- | --- |
| Файл | `train.csv` 953 МБ или `train.csv.zip` 319 МБ |
| Строк | 1 503 424 |
| Колонок | 18 |
| Период | 2017-03-15 … 2017-03-28 (14 полных дней) |
| Target | `deal_probability`, непрерывный, `[0, 1]` |
| Средний target | 0.139 |
| Доля `deal_probability >= 0.5` | 12.1% |
| Пропуски | `param_3` 57%, `param_2` 44%, `description` 7.7%, `price` 5.7%, `image_top_1` 7.5% |

Файл кладу сюда:

```text
data/raw/avito/train.csv.zip
```

Скачать можно через Kaggle CLI (нужно принять правила):

```bash
kaggle competitions download -c avito-demand-prediction \
  -f train.csv -p data/raw/avito
```

Ноутбук принимает и `train.csv`, и `train.csv.zip`, поэтому распаковывать
архив не обязательно. `train_jpg.zip` (53 ГБ) и `test.csv` не используются:
картинки не моделируются, сабмит в закрытое соревнование не делается.

## Ноутбук

`notebooks/avito_catboost.ipynb` — без импорта локального `src/`.
Запускается в Kaggle и Colab.

### Kaggle

1. Создай Notebook → **Add Data → Competitions → Avito Demand Prediction**.
2. Загрузи `notebooks/avito_catboost.ipynb` или открой его в Kaggle.
3. **Run All**. По умолчанию `SAMPLE_FRAC = 0.5` (~750 тыс. строк).
   Accelerator можно выбрать `GPU` — ноутбук сам определит его и включит
   `task_type="GPU"`; без GPU всё пойдёт на CPU.

Можно запушить ноутбук через CLI. В `notebooks/kernel-metadata.json` уже
указан `id` `stemir4k/avito-demand-catboost`; если надо, поменяй username/slug
и выполни:

```bash
kaggle kernels push -p notebooks
kaggle kernels status stemir4k/avito-demand-catboost
kaggle kernels output stemir4k/avito-demand-catboost -p reports/kaggle
```

В `kernel-metadata.json` стоит `enable_gpu: true`; если нужен CPU-прогон,
поставь `false`. После прогона скачай `metrics.json` и `catboost_text.cbm`
с `model_metadata.json` в `reports/` и `models/`.

### Google Colab

1. Загрузи `train.csv.zip` в `/content` (или положи на Google Drive:
   `/content/drive/MyDrive/avito/train.csv.zip`).
2. Открой ноутбук и **Run All**. Если файла нет, ноутбук предложит
   загрузить его через `files.upload()`.
3. GPU не обязателен: ноутбук использует его автоматически, если он включён
   в runtime; иначе обучение идёт на CPU.

### Что делает ноутбук

- читает CSV/zip кусками, оставляет 14 полных дней;
- делит по датам:
  - train — 15–24 марта,
  - val — 25–26 марта (выбор лучшей итерации),
  - test — 27–28 марта (один раз, только оценка);
- берёт GPU, если он есть, иначе CPU;
- признаки: `region`, `city`, `category_name`, `param_1..3`, `user_type`,
  `image_top_1`, цена и `log1p(price)`, длины текстов, день недели, выходной;
- три модели: mean baseline, CatBoost без текста, CatBoost с текстом;
- метрики: RMSE, MAE, R² + ROC-AUC/PR-AUC для `deal_probability >= 0.5`;
- feature importance и графики;
- SQLite (`listings`, `dim_date`, `dim_category`) + 9 SQL-запросов
  только с `JOIN` / `GROUP BY` / `HAVING`, без оконных функций;
- артефакты: `metrics.json`, `model_comparison.csv`,
  `feature_importance.csv`, `sql_results.md`, `catboost_text.cbm`,
  `model_metadata.json`, `avito_artifacts.zip`.

## Результаты

Прогон: 50% выборки (751 653 строки после фильтра дат), Kaggle GPU,
CatBoost 1.2.10, 2000 итераций. Train — 532 394, val — 105 423, test —
113 836 строк. Источник цифр — `reports/metrics.json`.

| Модель | RMSE | MAE | R² | ROC-AUC (>=0.5) | PR-AUC (>=0.5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean baseline | 0.2573 | 0.1880 | 0.000 | 0.500 | 0.1174 |
| CatBoost tabular | 0.2232 | 0.1495 | 0.2472 | 0.8085 | 0.4026 |
| CatBoost + text | **0.2232** | 0.1501 | 0.2472 | **0.8104** | **0.4064** |

Текст дал +0.00001 RMSE, то есть почти ничего. По MAE он даже чуть хуже:
0.1501 против 0.1495. ROC-AUC/PR-AUC немного выше (0.810 vs 0.809 и
0.406 vs 0.403). При этом `title` (11.9%) и `description` (8.9%) входят
в топ-5 feature importance — похоже, они дублируют сигнал категорий и цены.

SQL-срезы (9 запросов, `JOIN` / `GROUP BY` / `HAVING`):

- услуги — 40.3% среднего `deal_probability`, одежда — 4.7%;
- private — 14.9%, company — 12.4%, shop — 6.4%;
- без цены — 21.6%, цена 5–20 тыс. — 18.5%, <500 — 10.2%;
- описание 100–299 символов — 16.4%, без описания — 7.6%;
- топ feature importance: `param_1` 17.1%, `title` 11.9%, `price` 9.3%.

## Локально: данные, SQL и тесты

Нужен [uv](https://docs.astral.sh/uv/) и Python 3.11.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt

make data SAMPLE_FRAC=0.5   # прочитать zip, собрать parquet-сплиты
make db                     # SQLite: listings + dim_date + dim_category
make sql                    # выполнить sql/analysis.sql -> reports/sql_results.md
make test                   # синтетические тесты, без 1.5 ГБ данных
```

`make all` делает `data + db + sql + test`. `make train` просто напоминает,
что обучение — в ноутбуке.

## Инференс

В репозитории только код и небольшие отчёты: модель `catboost_text.cbm`
(27 МБ) не коммитится. Скачай её из output ноутбука в `models/` вместе с
`model_metadata.json`, потом:

```bash
make predict \
  INPUT=data/raw/avito/train.csv.zip \
  OUTPUT=reports/predictions.csv
```

`src/predict.py` принимает сырой CSV/zip или уже готовые фичи, применяет
`add_features`, CatBoost `Pool` с `cat_features`/`text_features` и пишет
`item_id`, `prediction` (и `y_true`, если target есть во входе).

## Что не делал

- Картинки не трогал: `train_jpg.zip` весит 53 ГБ, беру только `has_image`
  и `image_top_1`.
- Взял 50% строк. Полный прогон дольше, результаты будут другие.
- Один seed, без Optuna. GPU-обучение недетерминировано, поэтому метрики
  могут немного отличаться.
- Это не Kaggle LB: test — всего два дня, 27–28 марта.
- Текст в CatBoost — bag-of-words, не LLM. Следующий шаг — эмбеддинги
  `title`/`description`.

## Структура

```text
.
├── README.md
├── notebooks/
│   ├── avito_catboost.ipynb   # обучение на Kaggle/Colab
│   └── kernel-metadata.json   # опционально для kaggle kernels push
├── sql/
│   └── analysis.sql           # 9 запросов, JOIN / GROUP BY / HAVING
├── src/
│   ├── config.py              # пути и константы
│   ├── data.py                # чтение zip, фичи, split
│   ├── build_db.py            # SQLite
│   ├── sql_report.py          # SQL в Markdown
│   └── predict.py             # инференс CatBoost
├── tests/
│   ├── conftest.py            # синтетические данные
│   ├── test_data.py
│   ├── test_sql.py
│   └── test_predict.py
├── data/raw/avito/            # train.csv.zip (gitignored)
├── data/processed/            # parquet-сплиты (gitignored)
├── avito_artifacts/           # сырые артефакты Kaggle-прогона (gitignored)
├── models/                    # catboost_text.cbm + metadata (gitignored)
└── reports/                   # metrics, SQL и графики
```
