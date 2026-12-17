"""Builds the OlistGuard fraud dataset from raw Olist CSVs.

Reads raw/olist_*.csv, writes train_fraud.parquet, test_fraud.parquet and customer_features.parquet.
Olist has no fraud labels, so is_fraud is a seeded rule-based label on real order features.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAW_DIR = Path(__file__).resolve().parent / "raw"
FEATURE_COLS = [
    "total_items_count", "total_products_price", "total_freight_value", "freight_ratio",
    "total_payment_value", "max_installments", "payment_sequential_count",
    "has_credit_card", "has_voucher", "has_boleto", "order_hour", "order_dayofweek",
]
DEFAULT_PARAMS = {"random_seed": 42, "test_cutoff_date": "2018-01-01"}
FRAUD_RATE = 0.03


def load_params(path):
    params = dict(DEFAULT_PARAMS)
    if Path(path).exists():
        params.update(yaml.safe_load(Path(path).read_text())["split"])
    return params


def build_orders():
    orders = pd.read_csv(RAW_DIR / "olist_orders_dataset.csv", parse_dates=["order_purchase_timestamp"])
    customers = pd.read_csv(RAW_DIR / "olist_customers_dataset.csv")
    items = pd.read_csv(RAW_DIR / "olist_order_items_dataset.csv")
    payments = pd.read_csv(RAW_DIR / "olist_order_payments_dataset.csv")

    items_agg = items.groupby("order_id").agg(
        total_items_count=("order_item_id", "count"),
        total_products_price=("price", "sum"),
        total_freight_value=("freight_value", "sum"),
    )
    payments_agg = payments.assign(
        has_credit_card=payments["payment_type"].eq("credit_card"),
        has_voucher=payments["payment_type"].eq("voucher"),
        has_boleto=payments["payment_type"].eq("boleto"),
    ).groupby("order_id").agg(
        total_payment_value=("payment_value", "sum"),
        max_installments=("payment_installments", "max"),
        payment_sequential_count=("payment_sequential", "count"),
        has_credit_card=("has_credit_card", "max"),
        has_voucher=("has_voucher", "max"),
        has_boleto=("has_boleto", "max"),
    )

    df = (
        orders.merge(customers[["customer_id", "customer_unique_id"]], on="customer_id")
        .join(items_agg, on="order_id", how="inner")
        .join(payments_agg, on="order_id", how="inner")
    )
    df["freight_ratio"] = df["total_freight_value"] / df["total_products_price"].clip(lower=0.01)
    df["order_hour"] = df["order_purchase_timestamp"].dt.hour
    df["order_dayofweek"] = df["order_purchase_timestamp"].dt.dayofweek
    for col in ["has_credit_card", "has_voucher", "has_boleto"]:
        df[col] = df[col].astype(int)

    df = df.rename(columns={"customer_id": "olist_customer_id", "customer_unique_id": "customer_id",
                            "order_purchase_timestamp": "event_timestamp"})
    df = df[["order_id", "customer_id", "event_timestamp", *FEATURE_COLS]]
    return df.sort_values("event_timestamp").reset_index(drop=True)


def add_fraud_label(df, seed):
    rng = np.random.default_rng(seed)
    z = lambda s: (s - s.mean()) / s.std()
    risk = (
        1.2 * z(np.log1p(df["total_payment_value"]))
        + 0.8 * z(df["max_installments"])
        + 0.8 * df["has_voucher"]
        + 0.6 * z(df["freight_ratio"])
        + 0.7 * df["order_hour"].between(0, 5)
        + rng.normal(0, 1.5, len(df))
    )
    df["is_fraud"] = (risk > risk.quantile(1 - FRAUD_RATE)).astype(int)
    return df


def build_customer_features(df):
    last_order = df.groupby("customer_id")["event_timestamp"].transform("max")
    in_last_7d = df["event_timestamp"] > last_order - pd.Timedelta(days=7)
    features = df.assign(in_last_7d=in_last_7d).groupby("customer_id").agg(
        prior_orders_last_7d=("in_last_7d", "sum"),
        avg_payment_value=("total_payment_value", "mean"),
        max_installments_hist=("max_installments", "max"),
        credit_card_ratio=("has_credit_card", "mean"),
    ).reset_index()
    snapshot = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)
    features["event_timestamp"] = snapshot
    features["created_timestamp"] = snapshot
    return features.astype({
        "prior_orders_last_7d": "int64",
        "avg_payment_value": "float32",
        "max_installments_hist": "int64",
        "credit_card_ratio": "float32",
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "data"))
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()
    params = load_params(args.params)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = add_fraud_label(build_orders(), params["random_seed"])
    is_test = df["event_timestamp"] >= pd.Timestamp(params["test_cutoff_date"])
    df[~is_test].to_parquet(out / "train_fraud.parquet", index=False)
    df[is_test].to_parquet(out / "test_fraud.parquet", index=False)
    build_customer_features(df).to_parquet(out / "customer_features.parquet", index=False)

    print(f"train: {(~is_test).sum()} orders, fraud rate {df[~is_test]['is_fraud'].mean():.2%}")
    print(f"test: {is_test.sum()} orders, fraud rate {df[is_test]['is_fraud'].mean():.2%}")
    print(f"customer features: {df['customer_id'].nunique()} customers -> {out}")


if __name__ == "__main__":
    main()