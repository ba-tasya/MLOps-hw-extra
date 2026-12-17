"""
Определение сущностей и FeatureView для Feast Feature Store.
HW07: Feast Definitions.
"""

from datetime import timedelta
from feast import (
    Entity,
    FeatureView,
    Field,
    FileSource,
    ValueType,
)
from feast.types import Float32, Int64

# 1. Определение сущности покупателя
customer_entity = Entity(
    name="customer_id",
    join_keys=["customer_id"],
    value_type=ValueType.STRING,
    description="Уникальный идентификатор покупателя Olist",
)

# 2. Офлайн-источник признаков
customer_stats_source = FileSource(
    name="customer_stats_source",
    path="data/customer_features.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

# 3. FeatureView с агрегированными признаками активности
customer_activity_fv = FeatureView(
    name="customer_activity_features",
    entities=[customer_entity],
    ttl=timedelta(days=90),
    schema=[
        Field(name="prior_orders_last_7d", dtype=Int64),
        Field(name="avg_payment_value", dtype=Float32),
        Field(name="max_installments_hist", dtype=Int64),
        Field(name="credit_card_ratio", dtype=Float32),
    ],
    online=True,
    source=customer_stats_source,
    tags={"team": "antifraud", "tier": "tier_1"},
)
