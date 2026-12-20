# Bank Marketing

Проект курса «Инженерные практики в ML и анализе данных». Базовая модель
прогнозирует подписку клиента на срочный вклад (`y`). Данные версионируются в DVC.

[Сайт проекта](https://ml-eng-practices-d5c575.gitlab.io/) · [Инструкция по обучению](https://ml-eng-practices-d5c575.gitlab.io/setup.html) · [Сборка документации](#документация-проекта)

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
uv run --locked dvc repro prepare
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

## Эксперименты в MLflow

Команды установки, подготовки данных и запуска ДЗ 3 выполняются из корня Git-клона.

```sh
uv sync --locked
uv run --locked dvc repro prepare
uv run --locked python -m src.experiments
```

Скрипт проверяет контрольную сумму `data/processed/bank.csv` для `data-v2`.
В эксперименте `Bank Marketing HW3` появляются три запуска на одном разбиении.
У каждого сохраняются параметры, метрики, модель и теги `data_version` и
`git_commit`. Повторный запуск создаёт новую группу из трёх runs с новым `batch_id`.
SQLite и артефакты остаются в локальной папке `artifacts/mlflow/`.

Для просмотра результатов запустите локальный интерфейс MLflow из той же папки.

```sh
uv run --locked mlflow ui --host 127.0.0.1 --port 5000 --workers 1 \
  --backend-store-uri sqlite:///artifacts/mlflow/tracking.db --no-serve-artifacts
```

В браузере перейдите на `http://127.0.0.1:5000`. В режиме **Model training**
откройте `Bank Marketing HW3`. Для сравнения
выберите три runs с одинаковым `batch_id` и нажмите **Compare**.

[Результаты и скриншоты ДЗ 3](reports/hw-3.md)

## Автоматизация обучения с DVC

Из корня свежего клона запустите весь пайплайн ДЗ 4. Первый запуск скачает
источник с UCI. Выполните те же команды на другой машине с Git, uv и доступом
к UCI и зависимостям проекта.

```sh
uv sync --locked
uv run --locked dvc dag
uv run --locked dvc repro
uv run --locked dvc metrics show
```

Этап `split` делит подготовленную таблицу на стратифицированные выборки.
`train` читает `data/split/train.csv` и сохраняет модель с преобразованиями
признаков в `artifacts/hw-4/model.pkl`. Этап `evaluate` читает эту модель и
`data/split/test.csv` и записывает пять метрик в `artifacts/hw-4/metrics.json`.

Параметры каждого этапа заданы в соответствующем разделе `params.yaml`.
Повторите `uv run --locked dvc repro` без изменений, затем измените
`train.max_depth` с 12 на 8 и выполните команду ещё раз. DVC пересчитает
обучение и оценку. При отдельном изменении `evaluate.threshold` пересчитывается
только оценка. Чтобы воспроизвести результат ДЗ 3, верните глубину 12 и порог 0.5
и повторите запуск.

[Отчёт по ДЗ 4](reports/hw-4.md)

## Проверки и обучение в GitLab CI

В [отчёте ДЗ 5](reports/hw-5.md) есть скриншоты, метрики и команды для
воспроизведения ошибки и её исправления. Без входа в GitLab доступны
[артефакты запуска](https://gitlab.com/LimonPanda/ml-eng-practices/-/packages/81455277)
и [файлы модели 0.1.0](https://gitlab.com/LimonPanda/ml-eng-practices/-/packages/81455290).

Для просмотра следующих страниц нужен доступ к проекту в GitLab.

- [Последние успешные пайплайны main, новые сверху](https://gitlab.com/LimonPanda/ml-eng-practices/-/pipelines?ref=main&status=success)
- [Успешный пайплайн № 3225668739](https://gitlab.com/LimonPanda/ml-eng-practices/-/pipelines/3225668739)
- [Эксперименты](https://gitlab.com/LimonPanda/ml-eng-practices/-/ml/experiments) и [реестр моделей](https://gitlab.com/LimonPanda/ml-eng-practices/-/ml/models)

В корне репозитория с Python 3.12 и uv 0.13.9 выполните те же команды,
что и в [.gitlab-ci.yml](.gitlab-ci.yml).

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python -m pytest -q
uv run --locked dvc repro
uv run --locked python -m src.ci_tracking
```

Задачи `lint` и `test` независимы. На нашем Runner они выполняются по очереди.
После успеха обеих проверок
`smoke-train` воспроизводит пайплайн ДЗ 4 и сохраняет
`artifacts/hw-4/metrics.json` как артефакт CI. При первом запуске нужен доступ
к UCI. Для тестов достаточно синтетических данных.

Локально и в тестовых ветках результаты попадают в эксперимент
`bank-marketing-ci` в локальном MLflow. Интерфейс запускается командой из
раздела ДЗ 3. В GitLab на основной ветке для публикации нужны две переменные
проекта в Settings → CI/CD → Variables. Обе защищены, основная ветка тоже.

| Переменная | Значение |
| --- | --- |
| `MLFLOW_TRACKING_URI` | `https://gitlab.com/api/v4/projects/90547339/ml/mlflow` для этого проекта. Для своего проекта подставьте его ID. |
| `MLFLOW_TRACKING_TOKEN` | Токен с правом `api` и ролью от Developer, видимость Masked and hidden. |

В GitLab каждый запуск на `main` получает теги `gitlab.CI_JOB_ID`, `pipeline_url`,
`data_version`, `data_md5` и `git_commit`. После записи эксперимента
`smoke-train` публикует выбранный в ДЗ 3 случайный лес в Model registry.
Версия `bank-marketing-random-forest` / `0.1.0` хранит модель, метрики,
описание данных и идентификатор исходного запуска `source_run_id`.
При следующих запусках готовая версия сохраняется.

[Отчёт по ДЗ 5](reports/hw-5.md)

## Документация проекта

[Сайт Bank Marketing](https://ml-eng-practices-d5c575.gitlab.io/) объединяет
описание данных, инструкцию по запуску, сравнение трёх моделей и схему пайплайна.

[![Главная страница Bank Marketing](reports/hw-6/home.png)](https://ml-eng-practices-d5c575.gitlab.io/)

Установите [Quarto CLI 1.11.9](https://github.com/quarto-dev/quarto-cli/releases/tag/v1.11.9)
для вашей ОС. Из корня репозитория выполните одну команду.

```sh
quarto render docs
```

Результат сборки — `docs/_site/index.html`. Для локального просмотра запустите
`quarto preview docs` и откройте адрес из терминала. Данные UCI, Python и сервер
MLflow для сборки сайта не требуются. [Фильтр Quarto](docs/metrics.lua)
строит таблицу и оба графика из [файла метрик ДЗ 3 в формате JSON](docs/assets/metrics.json).
На [странице экспериментов](https://ml-eng-practices-d5c575.gitlab.io/results.html)
можно скачать значения для трёх моделей. Служебные теги запусков остаются в MLflow.

При изменении `docs/` или `.gitlab-ci.yml` в `main` задача `publish-docs` собирает
сайт и передаёт каталог `docs/_site` в GitLab Pages.

[Отчёт по ДЗ 6](reports/hw-6.md)
