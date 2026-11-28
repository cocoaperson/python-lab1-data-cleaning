# Витрина ЛР3

20000 случайных записей (seed=42), непустая высота. Имена сохраняются для ЛР4.
Модель получает исходные поля и вычисляет признаки своим Pipeline; f__ — материализованная витрина.
Экспортные статистики и отбор обучены только на train; каждый CV-fold переобучает их самостоятельно.
Идентификаторы и обе цели сохранены для аудита, но не являются входами модели. Разбиение по птицам.

| Колонка | Тип | Источник | Расчёт / роль | Модель |
|---|---|---|---|---|
| id | string | clean.parquet | Ключ / цель / аудит разбиения | Нет |
| minimum_distance_above_surface_in_meters | float64 | clean.parquet | Ключ / цель / аудит разбиения | Нет |
| scientific_name | category | clean.parquet | Ключ / цель / аудит разбиения | Нет |
| event_date | datetime64[us, UTC] | clean.parquet | Исходное поле для FeatureBuilder | Сырой вход |
| organism_id | category | clean.parquet | Ключ / цель / аудит разбиения | Нет |
| sex | category | clean.parquet | Исходное поле для FeatureBuilder | Сырой вход |
| dynamic_properties | string | clean.parquet | Исходное поле для FeatureBuilder | Сырой вход |
| sampling_effort | string | clean.parquet | Исходное поле для FeatureBuilder | Сырой вход |
| decimal_latitude | float64 | clean.parquet | Исходное поле для FeatureBuilder | Сырой вход |
| decimal_longitude | float64 | clean.parquet | Исходное поле для FeatureBuilder | Сырой вход |
| coordinate_uncertainty_in_meters | Int32 | clean.parquet | Исходное поле для FeatureBuilder | Сырой вход |
| seconds_since_previous | Int32 | clean.parquet | Исходное поле для FeatureBuilder | Сырой вход |
| catch_location | string | clean.parquet | Ключ / цель / аудит разбиения | Нет |
| split | str | clean.parquet | Ключ / цель / аудит разбиения | Нет |
| f__decimal_latitude | float64 | Исходные числовые | Исходное числовое измерение без преобразования, float64 | Да, через тот же FeatureBuilder |
| f__coordinate_uncertainty_in_meters | float64 | Исходные числовые | Исходное числовое измерение без преобразования, float64 | Да, через тот же FeatureBuilder |
| f__seconds_since_previous | float64 | Исходные числовые | Исходное числовое измерение без преобразования, float64 | Да, через тот же FeatureBuilder |
| f__sex | object | Категории | Исходный пол, пропуск = unknown | Да, через тот же FeatureBuilder |
| f__catch_location | object | Категории | Поле из dynamic_properties | Да, через тот же FeatureBuilder |
| f__device_frequency | float64 | Категории | Доля device_info_serial в train; новая птица = 0 | Да, через тот же FeatureBuilder |
| f__year | float64 | Дата | Компонента year event_date в UTC; weekday 0–6 | Да, через тот же FeatureBuilder |
| f__month | float64 | Дата | Компонента month event_date в UTC; weekday 0–6 | Да, через тот же FeatureBuilder |
| f__day | float64 | Дата | Компонента day event_date в UTC; weekday 0–6 | Да, через тот же FeatureBuilder |
| f__hour | float64 | Дата | Компонента hour event_date в UTC; weekday 0–6 | Да, через тот же FeatureBuilder |
| f__minute | float64 | Дата | Компонента minute event_date в UTC; weekday 0–6 | Да, через тот же FeatureBuilder |
| f__weekday | float64 | Дата | Компонента weekday event_date в UTC; weekday 0–6 | Да, через тот же FeatureBuilder |
| f__weekend | float64 | Дата | День недели >=5 | Да, через тот же FeatureBuilder |
| f__days_since_deployment | float64 | Дата | Дни с tracking_started_at | Да, через тот же FeatureBuilder |
| f__deployment_month | float64 | Дата | Месяц tracking_started_at, 1–12 | Да, через тот же FeatureBuilder |
| f__hour_sin | float64 | Дата | sin(2π × hour / 24) | Да, через тот же FeatureBuilder |
| f__hour_cos | float64 | Дата | cos(2π × hour / 24) | Да, через тот же FeatureBuilder |
| f__month_sin | float64 | Дата | sin(2π × month / 12) | Да, через тот же FeatureBuilder |
| f__month_cos | float64 | Дата | cos(2π × month / 12) | Да, через тот же FeatureBuilder |
| f__weekday_sin | float64 | Дата | sin(2π × weekday / 7) | Да, через тот же FeatureBuilder |
| f__weekday_cos | float64 | Дата | cos(2π × weekday / 7) | Да, через тот же FeatureBuilder |
| f__minute_sin | float64 | Дата | sin(2π × minute / 60) | Да, через тот же FeatureBuilder |
| f__minute_cos | float64 | Дата | cos(2π × minute / 60) | Да, через тот же FeatureBuilder |
| f__night_utc | float64 | Дата | Час <6 или >=20 | Да, через тот же FeatureBuilder |
| f__location_count | float64 | Агрегаты по группе | Число train-записей места отлова | Да, через тот же FeatureBuilder |
| f__text_length | float64 | Текст | Число символов двух исходных JSON-строк | Да, через тот же FeatureBuilder |
| f__text_has_oostende | float64 | Текст | 1, если oostende есть в JSON-метаданных без учёта регистра; иначе 0 | Да, через тот же FeatureBuilder |
| f__text_has_zeebrugge | float64 | Текст | 1, если zeebrugge есть в JSON-метаданных без учёта регистра; иначе 0 | Да, через тот же FeatureBuilder |
| f__text_has_vlissingen | float64 | Текст | 1, если vlissingen есть в JSON-метаданных без учёта регистра; иначе 0 | Да, через тот же FeatureBuilder |
| f__text_has_terminals | float64 | Текст | 1, если terminals есть в JSON-метаданных без учёта регистра; иначе 0 | Да, через тот же FeatureBuilder |
| f__latitude_band | object | Категории | Интервалы широты -90,40,48,51,53,90 | Да, через тот же FeatureBuilder |

## Отброшенные кандидаты
- entity_device_count: dominant_share > 0.95
- entity_date_count: dominant_share > 0.95
- entity_interval_count: dominant_share > 0.95
- decimal_longitude: |Pearson| > 0.9 with decimal_latitude
- dayofyear: |Pearson| > 0.9 with month
- weekofyear: |Pearson| > 0.9 with month
- days_from_start: |Pearson| > 0.9 with year
- location_uncertainty_median: |Pearson| > 0.9 with location_count
- uncertainty_deviation: |Pearson| > 0.9 with coordinate_uncertainty_in_meters
- text_words: |Pearson| > 0.9 with text_length
- text_has_vismijn: |Pearson| > 0.9 with location_count
- distance_capture_coast: |Pearson| > 0.9 with decimal_latitude
- solar_hour: |Pearson| > 0.9 with hour

## Исключение утечки
- Высота и height_missing/height_negative/height_iqr_flag/height_mad_flag не подаются ни в одну модель.
- scientific_name и vernacular_name не подаются в классификатор; species не используется и в регрессоре для общего контракта.
- id, occurrence_id, organism_id, organism_name и буквальный device_info_serial исключены; organism_id используется только для разбиения.
- Агрегаты высоты не создаются. Все частоты, групповые медианы, отбор и импутация обучаются внутри CV.
- Статистика текста описывает структуру метаданных и географию отлова, а не свободную речь.