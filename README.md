# Bank Marketing

Проект курса «Инженерные практики в ML и анализе данных». Базовая модель
прогнозирует подписку клиента на срочный вклад (`y`). Данные версионируются в DVC.

## Данные

Используется `bank-full.csv` из [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing),
45 211 наблюдений. Авторы — S. Moro, P. Rita и P. Cortez.
[DOI](https://doi.org/10.24432/C5K306). Лицензия — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Скрипт скачивает исходный архив без токена, проверяет схему и число строк
и сохраняет CSV в `data/raw/`.

## Запуск базовой модели

Нужны Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) и доступ
к интернету. Выполните команды из корня клонированного репозитория.
`uv` при необходимости установит Python 3.12.

```sh
uv sync --locked
uv run python -m src.get_data
uv run pre-commit install
uv run pre-commit run --all-files
uv run python -m src.train
```

Для отдельного запуска линтера и проверки форматирования:

```sh
uv run ruff check
uv run ruff format --check
```

Обучение сохраняет полный pipeline с преобразованиями признаков в
`artifacts/model.pkl` и метрики отложенной выборки в `artifacts/metrics.json`.
Для числовых признаков применяется масштабирование, для категориальных — one-hot
кодирование. Логистическая регрессия оценивается на стратифицированном разбиении
80/20 с `random_state=42`. Признак `duration` исключён, так как он известен после
звонка. ROC AUC и average precision оценивают ранжирование, F1 использует
стандартный порог модели. Случайное разбиение служит для сравнения экспериментов
на этой таблице. Для оценки на будущих кампаниях нужна отдельная временная проверка.

[Отчёт по ДЗ 1](reports/hw-1.md)

## Воспроизведение данных с DVC

В чистом клоне выполните:

```sh
uv sync --locked
uv run --locked dvc repro
uv run --locked dvc status
```

Этап `get_data` скачивает источник с UCI и записывает `data/raw/bank-full.csv`.
Этап `prepare` создаёт `data/processed/bank.csv`. Для запуска с нуля нужны доступ
к UCI и установленные зависимости проекта. Чтобы воспроизвести конкретную версию,
сначала выполните `git switch --detach data-v1` или `git switch --detach data-v2`.

## Восстановление через DVC-хранилище

Git хранит код, теги и контрольные суммы в `dvc.lock`. Готовые CSV лежат в DVC-хранилище.
По умолчанию remote `local` ищет данные в `~/projects/dvc-storage/bank-marketing`.
С доступом к этому каталогу можно восстановить версию из свежего клона:

```sh
git switch --detach data-v1
uv sync --locked
uv run --locked dvc pull
uv run --locked dvc status
```

Для второй версии переключитесь на `data-v2` и повторите `dvc pull` и `dvc status`.
На другой машине нужен доступ к тому же хранилищу или копия его содержимого.
Если путь отличается, задайте его для текущего клона:

```sh
uv run --locked dvc remote modify --local local url /path/to/bank-marketing-dvc
```

Чтобы заново наполнить локальное хранилище обеими версиями, создайте его каталог
и на каждом теге выполните `dvc repro`, затем `dvc push` через `uv run --locked`.

[Описание данных](data/README.md) · [Отчёт по ДЗ 2](reports/hw-2.md)
