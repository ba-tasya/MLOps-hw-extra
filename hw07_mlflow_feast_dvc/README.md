# Домашнее задание 07: Feature Store (Feast), версионирование данных (DVC) и трекинг с MLflow

В этом задании вы внедрите профессиональный Data Science / MLOps стек в платформу **OlistGuard**:

1. **DVC**: версионирование данных и воспроизводимый пайплайн предобработки.
2. **Feast Feature Store**:
   - **Offline Store**: локальный Parquet / FileSource (как в демо лекции 7).
   - **Online Store**: Redis для online-признаков.
3. **Optuna + MLflow**: HPO с nested runs.
4. **MLflow Model Registry**: Custom PyFunc + alias **Champion**.

> ClickHouse из HW03/HW04 остаётся источником DWH/dbt. В базовом HW07 offline store Feast — **file**, чтобы стек совпадал с демо и поднимался без отдельного Feast-ClickHouse драйвера.

---

## Архитектура компонента

```
[ Parquet (common/data + DVC preprocess) ]
                    │
                    ▼
         [ Feast Feature Store ]
         ├── Offline: file (Parquet FileSource)
         └── Online: Redis
                    │
                    ▼
   [ Optuna HPO ] ──▶ [ MLflow Tracking ]
                    │
                    ▼
          [ Custom PyFunc + Champion ]
```

Serving-клиент при online-инференсе сначала вызывает `feast.get_online_features`, затем передаёт готовый feature-frame в PyFunc (как в демо лекции 7).

---

## Структура проекта

```text
hw07_mlflow_feast_dvc/
├── dvc_pipeline/
│   ├── dvc.yaml                 # Пайплайн preprocess
│   └── params.yaml
├── feature_store/
│   ├── feature_store.yaml       # Feast: file offline + Redis online
│   └── features.py              # Entity + FeatureView
├── training/
│   ├── train_optuna.py          # HPO + nested MLflow runs
│   ├── pyfunc_model.py          # Custom PyFunc (скоринг по feature-frame)
│   └── promote_model.py         # register + alias Champion
├── tests/
│   └── test_mlflow_pipeline.py
├── Dockerfile                   # MLflow-образ + psycopg2/boto3 (как в демо лекции 7)
├── docker-compose.yml           # MLflow, MinIO, Postgres, Redis (+ опц. local CH)
├── pyproject.toml
└── README.md
```

---

## Задачи студента (Пошаговый план)

### 1. Инфраструктура
```bash
docker compose up -d --build
```
Сервисы (порты на хосте):
- **MLflow UI**: `http://localhost:5000`
- **MinIO API**: `http://localhost:9000`, **console**: `http://localhost:9001`  
  логин/пароль: `minio_admin` / `minio_password`
- **Redis**: `localhost:6379`
- **Postgres (MLflow backend)**: `localhost:5432`

ClickHouse из HW03 (`localhost:8123`) можно держать запущенным параллельно: native-порт CH вынесен на `:9009`, MinIO занимает `:9000`.  
Локальный ClickHouse внутри этого compose **по умолчанию не стартует** (конфликт с HW03 на `:8123`). Нужен только для изолированного стенда:

```bash
docker compose --profile with-local-ch up -d --build
```

Перед стартом подготовьте датасет:
```bash
cd ../common && uv sync && uv run python prepare_fraud_dataset.py
```

### 2. Feature Store (`feature_store/`)
1. Проверьте Entity `customer_id` и FeatureView в `features.py`.
2. Примените схему и материализуйте в Redis:
   ```bash
   cd feature_store
   uv run feast apply
   uv run feast materialize-incremental $(date +%Y-%m-%d)
   cd ..
   ```

### 3. HPO (`training/train_optuna.py`)
Реализуйте `objective(trial)` с nested MLflow runs (`nested=True`), логируя `depth`, `learning_rate`, `l2_leaf_reg` и `val_pr_auc`.

### 4. PyFunc + Champion
1. В `pyfunc_model.py` реализуйте `predict()` через `predict_proba` (вход — уже собранный feature DataFrame).
2. В `promote_model.py` зарегистрируйте модель и назначьте alias `Champion`.

---

## Самопроверка

```bash
uv sync
uv run pytest tests/ -v
```

---

## Definition of Done

- [ ] **Feast (30)**: Entity/FeatureView, `feast apply`, materialize в Redis.
- [ ] **Optuna + MLflow (40)**: nested runs, метрики PR-AUC в UI.
- [ ] **Registry + PyFunc (30)**: PyFunc-упаковка, alias Champion, тесты зелёные.
