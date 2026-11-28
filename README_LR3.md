# ЛР3 — статистика, временные ряды и модели

Продолжение ЛР2 на том же clean.parquet: GPS-наблюдения чаек INBO, 1 600 000 строк, 145 птиц, 2 вида. Ветка `lab3-statistics-models` происходит от `lab2-eda` и сохраняет историю ЛР1/ЛР2. [Гипотезы до расчётов](https://github.com/cocoaperson/python-lab1-data-cleaning/commit/d5f4284e464d7aea108a6c49d2101a0cd2e623ae).

## Установка и запуск

Требуется Python 3.12.14. Зависимости фиксирует `poetry.lock`; альтернативный полный список — `requirements.txt`.

```powershell
poetry install
# Поместить неизменный результат ЛР1 в data/processed/clean.parquet
poetry run python -m src.stats
poetry run python -m src.series
poetry run python -m src.features
poetry run python -m src.clusters
poetry run python -m src.models
poetry run python -m unittest tests.test_lab3 -v
poetry run python -m ipykernel install --user --name python-lr3 --display-name "Python LR3"
poetry run jupyter lab
```

В локальной папке с готовой `.venv` вместо `poetry run python` можно использовать `.\.venv\Scripts\python.exe`. В Jupyter выбрать ядро Python LR3, затем Restart Kernel → Run All. Блокноты 04–08 запускать по порядку. Они сами выполняют свои модули; готовые файлы результатов не требуются. Перед 07/08 должна быть создана витрина 06_features.

## Результаты и ограничения

| Часть | Результат |
|---|---|
| Статистика | Среднее 29,66 м; медиана 7 м; 2000 bootstrap-повторов; 3 заранее записанные гипотезы |
| Сравнение видов | По одной медиане на птицу: разность 7 м, 95% CI [3; 11], Mann–Whitney p=1,19e-6 |
| Ряд | 39 месяцев; первые 33 — train, последние 6 — test; сезонный naive MAE 124476,67 записей |
| Признаки | 31 после отбора; витрина 20000 строк, seed=42 |
| Кластеры | KMeans k=3; DBSCAN 9 кластеров, шум 12,94% |
| Регрессия | Baseline лучше Ridge/леса по train-CV; test MAE 26,555 м |
| Классификация | RandomForest: CV F1 macro 0,829±0,131; test 0,9292 против baseline 0,3976 |

Train/test разделены по птицам: 111/28 птиц и 16332/3668 записей, пересечений нет. Пять CV-fold тоже разделены по птицам. Все обучаемые преобразования и отбор находятся внутри Pipeline. Вид предсказывается по метаданным и измерениям, не по изображениям. Качество на новых местах отлова и будущих периодах не проверялось.

Высоты содержат отрицательные значения: применён `log1p(y+1100)`, а не неопределённый для части строк `log1p(y)`. Бутстрап общей медианы по GPS-точкам не учитывает зависимость внутри птицы. Для гипотез 1/2 единица анализа — птица; z-тест третьей гипотезы на точках имеет ограниченную интерпретацию, рядом дан парный bootstrap по птицам.

Свободного текста нет: используются реальные JSON-метаданные. Словарь содержит 9 слов и 6 биграмм; все приведены вместо искусственных 30. Для каждого вида показано по 5 встречающихся слов с наибольшим TF-IDF-контрастом. У Larus argentatus только 3 контраста положительны; 2 редких слова представлены слабее общего среднего. У исходной группы только 2 вида; дополнительно индексированы 5 мест отлова. Эти решения записаны в [уточнениях](docs/lr3_deviations.md).

## Передача в ЛР4

- `models/classifier.joblib` — выбранный Pipeline случайного леса.
- `models/regressor.joblib` — лучший по MAE baseline, также полный Pipeline.
- `models/importance.json` — топ-10 вычисленных признаков классификатора; важность на отложенных данных.
- `models/importance_all.json` — обе задачи; `models/metadata.json` — метрики и входы.
- `data/processed/features.parquet` и [FEATURES.md](FEATURES.md) — витрина и полный словарь.

Входы Pipeline: `event_date`, `sex`, `dynamic_properties`, `sampling_effort`, `decimal_latitude`, `decimal_longitude`, `coordinate_uncertainty_in_meters`, `seconds_since_previous`. `dynamic_properties` и `sampling_effort` — строки JSON исходной схемы. Предобработка импортируется из `src.features`; загрузку joblib выполнять из корня проекта. Контракт названий сохраняется.

## Контроль

Для шага 14 витрина и models/ были вынесены из проекта и восстановлены двумя командами `python -m src.features` и `python -m src.models`. Витрина побайтно совпала, прогнозы обеих моделей на 100 тестовых строках совпали, входной Parquet не изменился. [Протокол](docs/lr3_validation.json), [пять свежих запусков блокнотов](docs/lr3_notebook_validation.json).

Исходные данные, отдельные графики, временные результаты, модели и Word-отчёт не публикуются в Git. Вычисленные таблицы и рисунки встроены в пять блокнотов. Word-отчёт расположен локально в папке ЛР3.
