# MLOps-hw-extra

## Описание

OlistGuard: детекция мошеннических заказов на датасете Olist

* Feast: Entity и FeatureView по покупателю, `feast apply`, materialize в Redis
* DVC: версионирование сырых данных и пайплайн подготовки датасета, remote в MinIO
* Optuna + MLflow: подбор гиперпараметров CatBoost, каждый trial — вложенный run с `val_pr_auc`
* Model Registry: модель залогирована как PyFunc, зарегистрирована и помечена алиасом `Champion`

## Что пришлось доделать в шаблоне

* папки `common/` не было, сделала ее сама:
  - `prepare_fraud_dataset.py` собирает признаки заказа из сырых csv Olist
  - в Olist нет разметки фрода, поэтому `is_fraud` полусинтетический: считается риск-скор из суммы платежа, числа рассрочек, ваучеров, доли доставки и ночного времени заказа + шум, топ 3% помечены как фрод (seed 42)
  - train/test делятся по дате `2018-01-01`
  - там же считаются признаки покупателя для Feast (`customer_features.parquet`)
* `features.py`: `value_type=String` падал на `feast apply`, заменила на `ValueType.STRING`
* `train_optuna.py`: путь к данным `parents[3]` -> `parents[2]`, финальная модель логируется как PyFunc
* `promote_model.py`: дописала регистрацию модели и алиас `Champion`
* `dvc.yaml`: добавила зависимость от `common/raw` и выход `customer_features.parquet`
* образы `minio/minio` и `minio/mc` удалены с Docker Hub, заменила на форк `pgsty/silo`

## Шаг 0. Подготовка

* скачать [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) и положить csv в `common/raw/` (или `dvc pull`)
* поднять инфраструктуру (postgres, minio, redis, mlflow):
  - `cd hw07_mlflow_feast_dvc`
  - `docker compose up -d --build`
* поставить зависимости: `uv sync`, `source .venv/bin/activate`
* в WSL добавить имя `minio` в hosts, иначе MLflow не скачивает артефакты по presigned ссылкам:
  - `echo "127.0.0.1 minio" | sudo tee -a /etc/hosts`
  - после перезапуска WSL может понадобиться повторить

## Шаг 1. DVC

* `dvc init`, `dvc add common/raw`
* remote в MinIO:
  - `dvc remote add -d minio s3://dvc-storage`
  - `dvc remote modify minio endpointurl http://localhost:9000`
  - `dvc remote modify --local minio access_key_id minio_admin`
  - `dvc remote modify --local minio secret_access_key minio_password`
* `cd dvc_pipeline`, `dvc repro`, `dvc push`

<img width="821" height="89" alt="image" src="https://github.com/user-attachments/assets/a0426708-1b40-45dc-9995-f2b5771d7335" />


## Шаг 2. Данные

* `python common/prepare_fraud_dataset.py` (из корня репо) — пишет датасет в `common/data/`, отсюда читают обучение и Feast
* train: 44890 заказов, фрод 3.15%
* test: 53775 заказов, фрод 2.87%
* признаки покупателей: 95419

## Шаг 3. Feast

* из папки `hw07_mlflow_feast_dvc`:
* `cp ../common/data/customer_features.parquet feature_store/data/`
* `cd feature_store`
* `feast apply`
* `feast materialize-incremental $(date -u +%Y-%m-%dT%H:%M:%S)` — 95419 строк в Redis
* онлайн-признаки достаются через `store.get_online_features`, для неизвестного покупателя возвращаются пустые значения

<img width="364" height="80" alt="image" src="https://github.com/user-attachments/assets/66c92ed8-f1ef-49da-81df-24cd346a2fda" />


## Шаг 4. Optuna + MLflow

* `cd ..` (обратно в `hw07_mlflow_feast_dvc`)
* `python training/train_optuna.py`
* 3 trial, StratifiedKFold на 3 фолда, CatBoost со `scale_pos_weight`
* результаты:

| trial | depth | learning_rate | l2_leaf_reg | val_pr_auc |
|---|---|---|---|---|
| trial_0 | 7 | 0.182 | 4.75 | 0.442 |
| trial_1 | 4 | 0.019 | 8.67 | 0.498 |
| trial_2 | 4 | 0.031 | 9.84 | 0.504 |

<img width="1568" height="257" alt="image" src="https://github.com/user-attachments/assets/7fb6cb25-3e83-4553-9578-2a8f5c394a09" />

<img width="1568" height="630" alt="image" src="https://github.com/user-attachments/assets/e1840d27-b3c2-4eae-afc4-99bbc7f45f0f" />

<img width="1503" height="812" alt="image" src="https://github.com/user-attachments/assets/dff3be82-ba2a-4969-9901-990dcf98160c" />


## Шаг 5. Model Registry

* `python training/promote_model.py <run_id>`
* модель `OlistGuard_FraudClassifier` v1 с алиасом `Champion`
* загрузка `models:/OlistGuard_FraudClassifier@Champion` работает
* test PR-AUC = 0.4901 при доле фрода 0.0287, примерно в 17 раз лучше случайного
* тесты: `pytest tests/` — 4 passed

<img width="1568" height="398" alt="image" src="https://github.com/user-attachments/assets/97dfd21c-911f-40c8-b570-1be66c9f81cd" />
