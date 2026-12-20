# ДЗ 5. Непрерывная интеграция для Bank Marketing

[Pipeline № 3225543612](https://gitlab.com/LimonPanda/ml-eng-practices/-/pipelines/3225543612)
для коммита [1f0aa955](https://gitlab.com/LimonPanda/ml-eng-practices/-/commit/1f0aa955)
в ветке `main` прошёл за 3 мин 31 с. Runner выполнял по одному заданию
в Docker. В [конфигурации CI](../.gitlab-ci.yml) задачи `lint` и `test`
независимы, а `smoke-train` через `needs` требует успеха обеих проверок.
Локально и в CI используются Python 3.12, `uv sync --locked` и
[одинаковые команды](../README.md#проверки-и-обучение-в-gitlab-ci).

![Три успешных задания GitLab CI в ветке main](hw-5/pipeline.png)

## Проверки

[Ruff](https://gitlab.com/LimonPanda/ml-eng-practices/-/jobs/19163520983)
проверил код и форматирование 11 файлов.
[Pytest](https://gitlab.com/LimonPanda/ml-eng-practices/-/jobs/19163520984)
выполнил четыре теста за 9,92 с. Они проверяют преобразования признаков,
стратификацию и отсутствие пересечения выборок, предсказания сохранённой
модели с новой категорией и расчёт метрик по известным прогнозам.

В отдельном клоне проверили, что тест обнаруживает ошибку подготовки данных.
В коммите `2f4e1f1` условие для `previously_contacted` инвертировано.
Тест `test_prepare_data` получил `[1, 0, 0]` вместо ожидаемых `[0, 1, 1]`
и завершился с ошибкой. После исправления в `a63304c` все четыре теста прошли.
Отдельно проверили ненулевой код возврата Ruff при неиспользуемом импорте
и остановку DVC на этапе обучения при `max_depth=0`.

## Обучение и эксперимент

Задача [smoke-train](https://gitlab.com/LimonPanda/ml-eng-practices/-/jobs/19163520985)
скачала с UCI 45 211 строк, подготовила версию `data-v2` и обучила на 36 168
строках случайный лес из [ДЗ 3](hw-3.md). При 100 деревьях, глубине 12,
seed 42 и пороге 0,5 на 9 043 отложенных строках все пять метрик из
[артефакта metrics.json](https://gitlab.com/LimonPanda/ml-eng-practices/-/jobs/19163520985/artifacts/raw/artifacts/hw-4/metrics.json)
совпали с локальным запуском.

| Average Precision | ROC AUC | F1 | Precision | Recall |
| ---: | ---: | ---: | ---: | ---: |
| 0,451469 | 0,801615 | 0,277693 | 0,703846 | 0,172968 |

В [Model experiments](https://gitlab.com/LimonPanda/ml-eng-practices/-/ml/experiments)
эксперимент `bank-marketing-ci` получил запуск `02c702ae-73a5-48e7-a1da-5d498d9c777e`.
[Скрипт](../src/ci_tracking.py) передаёт параметры и метрики через MLflow,
связывает запуск с задачей тегом `gitlab.CI_JOB_ID=19163520985`, записывает
`git_commit`, `data_version`, `data_md5` и ссылку на pipeline.

![Лог smoke-train с ID запуска, публикацией версии и загрузкой артефакта CI](hw-5/run.png)

В [пакете запуска](https://gitlab.com/LimonPanda/ml-eng-practices/-/packages/81455277)
доступны модель с преобразованиями признаков, её описание, зависимости и
`metrics.json`. Контрольная сумма SHA-256 файла метрик совпала с артефактом CI.

![Артефакты запуска MLflow в GitLab Package registry](hw-5/package-run.png)

## Версия модели

Для ранжирования клиентов выбран случайный лес с наибольшей Average Precision
из трёх моделей ДЗ 3. В [Model registry](https://gitlab.com/LimonPanda/ml-eng-practices/-/ml/models)
зарегистрирована версия `bank-marketing-random-forest` / `0.1.0`. При публикации
скрипт передаёт описание UCI Bank Marketing, метрики и ID исходного запуска
в теге `source_run_id`. Повторная публикация готовой версии пропускается.

Проверили [файлы версии](https://gitlab.com/LimonPanda/ml-eng-practices/-/packages/81455290)
через GitLab Packages API. У всех пяти файлов модели совпали размеры и SHA-256
с пакетом запуска. SHA-256 файла `model.skops` —
`3af1ea1d9f40baa014a60e021a1f15683e22e44a96268a479b7d593be63294bf`.

![GitLab Package registry с версией модели 0.1.0 и пятью файлами](hw-5/package-version.png)
