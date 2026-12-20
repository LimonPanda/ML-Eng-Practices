# ДЗ 5. Непрерывная интеграция для Bank Marketing

Без входа в GitLab можно посмотреть скриншоты ниже, открыть
[пакет запуска с метриками](https://gitlab.com/LimonPanda/ml-eng-practices/-/packages/81455277)
и [файлы версии 0.1.0](https://gitlab.com/LimonPanda/ml-eng-practices/-/packages/81455290).
[Прямые ссылки на CI и MLflow](#gitlab) требуют доступа к проекту.

## Запуск в основной ветке

Пайплайн № 3225543612 для коммита [1f0aa955](https://gitlab.com/LimonPanda/ml-eng-practices/-/commit/1f0aa955)
в ветке `main` прошёл за 3 мин 31 с. Runner выполнял по одному заданию
в Docker. В [конфигурации CI](../.gitlab-ci.yml) задачи `lint` и `test`
независимы, а `smoke-train` через `needs` требует успеха обеих проверок.
Локально и в CI используются Python 3.12, `uv sync --locked` и
[одинаковые команды](../README.md#проверки-и-обучение-в-gitlab-ci).

![Три успешных задания GitLab CI в ветке main](hw-5/pipeline.png)

## Проверки

Ruff проверил код и форматирование 11 файлов.
Pytest выполнил четыре теста за 9,92 с. Они проверяют преобразования признаков,
стратификацию и отсутствие пересечения выборок, предсказания сохранённой
модели с новой категорией и расчёт метрик по известным прогнозам.

### Проверка quality gate

В ветке `hw5-quality-gate` проверили, блокирует ли ошибка подготовки данных
запуск обучения. В обоих запусках использовали один и тот же набор тестов.

| Запуск GitLab CI | Коммит | `lint` | `test` | `smoke-train` |
| --- | --- | --- | --- | --- |
| № 3225583804 с ошибкой | [2f4e1f1](https://gitlab.com/LimonPanda/ml-eng-practices/-/commit/2f4e1f1dd2fff971673c62e04a0061bd6664e42b) | Passed | Failed | Skipped |
| № 3225606867 после исправления | [a63304c](https://gitlab.com/LimonPanda/ml-eng-practices/-/commit/a63304cce52f8171ed6dd58a3a7e5b3093533dee) | Passed | Passed | Passed |

В первом запуске намеренно заменили условие `pdays != -1` на `pdays == -1`.
Для `pdays = [-1, 0, 7]` тест [test_prepare_data](../tests/test_pipeline.py)
получил `previously_contacted = [1, 0, 0]` вместо `[0, 1, 1]`.
Из-за падения теста GitLab пропустил обучение. После восстановления условия
`pdays != -1` прошли все четыре теста, и обучение завершилось успешно.

Локально также проверили, что Ruff возвращает ненулевой код при неиспользуемом
импорте, а DVC останавливает обучение при `max_depth=0`.

### Как повторить проверку локально

В отдельном каталоге клонируйте контрольную ветку из GitLab. На первом
коммите ожидается одна ошибка в `test_prepare_data` и три успешных теста.

```sh
git clone --branch hw5-quality-gate https://gitlab.com/LimonPanda/ml-eng-practices.git bank-gate
cd bank-gate
git switch --detach 2f4e1f1
uv run --locked python -m pytest -q
```

В том же каталоге переключитесь на исправление. Теперь проходят все четыре теста.

```sh
git switch --detach a63304c
uv run --locked python -m pytest -q
```

## Обучение и эксперимент

Задача `smoke-train` скачала с UCI 45 211 строк, подготовила версию `data-v2` и обучила на 36 168
строках случайный лес из [ДЗ 3](hw-3.md). При 100 деревьях, глубине 12,
seed 42 и пороге 0,5 на 9 043 отложенных строках все пять метрик из
[файла metrics.json в пакете запуска](https://gitlab.com/LimonPanda/ml-eng-practices/-/packages/81455277)
совпали с локальным запуском.

| Average Precision | ROC AUC | F1 | Precision | Recall |
| ---: | ---: | ---: | ---: | ---: |
| 0,451469 | 0,801615 | 0,277693 | 0,703846 | 0,172968 |

В Model experiments сохранён **Run 1** эксперимента `bank-marketing-ci`. ID запуска MLflow —
`02c702ae-73a5-48e7-a1da-5d498d9c777e`. [Скрипт](../src/ci_tracking.py)
сохранил параметры случайного леса, метрики и теги для воспроизведения запуска.

| Тег запуска | Значение |
| --- | --- |
| `gitlab.CI_JOB_ID` | 19163520985 |
| `pipeline_url` | Пайплайн № 3225543612 |
| `git_commit` | `1f0aa955f62c211520d58dd844ba3c1a4ad9204d` |
| `data_version` | `data-v2` |
| `data_md5` | `369f75e4bef60d5e68b032eb5fb47a97` |

![Пять метрик Run 1 на вкладке Performance в GitLab Model experiments](hw-5/run-metrics.png)

В [пакете запуска](https://gitlab.com/LimonPanda/ml-eng-practices/-/packages/81455277)
доступны модель с преобразованиями признаков, её описание, зависимости и
`metrics.json`. Контрольная сумма SHA-256 файла метрик совпала с артефактом CI.

![Шесть артефактов Run 1, включая metrics.json, MLmodel и model.skops](hw-5/run-artifacts.png)

## Версия модели

Для ранжирования клиентов выбран случайный лес с наибольшей Average Precision
из трёх моделей ДЗ 3. В Model registry
зарегистрирована версия `bank-marketing-random-forest` / `0.1.0`. При публикации
скрипт передаёт описание UCI Bank Marketing, метрики и ID исходного запуска
в теге `source_run_id`.

Проверили [файлы версии](https://gitlab.com/LimonPanda/ml-eng-practices/-/packages/81455290)
через GitLab Packages API. У всех пяти файлов модели совпали размеры и SHA-256
с пакетом запуска. SHA-256 файла `model.skops` —
`3af1ea1d9f40baa014a60e021a1f15683e22e44a96268a479b7d593be63294bf`.

![Карточка версии 0.1.0 в GitLab Model registry с описанием данных и признаков](hw-5/model-version.png)

### Повторный запуск

Пайплайн № 3225573751 на коммите `ff8c1c6` также прошёл. Задача `smoke-train`
создала новый запуск MLflow `1ab4e077-e6d1-48c8-93d4-4770cf569767`.
Файл `metrics.json` побайтно совпал с локальным. В журнале задачи видно,
что версия `0.1.0` сохранила связь с первым запуском и повторно не публиковалась.

## GitLab

Для просмотра пайплайнов, журналов задач и разделов MLflow войдите в GitLab
с учётной записью, у которой есть доступ к этим разделам.

| Пайплайн | Задания |
| --- | --- |
| [Основная ветка № 3225543612](https://gitlab.com/LimonPanda/ml-eng-practices/-/pipelines/3225543612) | [Ruff](https://gitlab.com/LimonPanda/ml-eng-practices/-/jobs/19163520983), [Pytest](https://gitlab.com/LimonPanda/ml-eng-practices/-/jobs/19163520984), [обучение](https://gitlab.com/LimonPanda/ml-eng-practices/-/jobs/19163520985) |
| [Повторный запуск № 3225573751](https://gitlab.com/LimonPanda/ml-eng-practices/-/pipelines/3225573751) | [Обучение](https://gitlab.com/LimonPanda/ml-eng-practices/-/jobs/19163704974) |
| [С ошибкой № 3225583804](https://gitlab.com/LimonPanda/ml-eng-practices/-/pipelines/3225583804) | [Упавший тест](https://gitlab.com/LimonPanda/ml-eng-practices/-/jobs/19163771715) |
| [После исправления № 3225606867](https://gitlab.com/LimonPanda/ml-eng-practices/-/pipelines/3225606867) | [Тесты](https://gitlab.com/LimonPanda/ml-eng-practices/-/jobs/19163918225), [обучение](https://gitlab.com/LimonPanda/ml-eng-practices/-/jobs/19163918226) |

[Model experiments](https://gitlab.com/LimonPanda/ml-eng-practices/-/ml/experiments) · [Model registry](https://gitlab.com/LimonPanda/ml-eng-practices/-/ml/models)
