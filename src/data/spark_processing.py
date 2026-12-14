"""Validate and clean the IBM Telco snapshot with local Spark."""
import argparse
import json
from pathlib import Path
from pyspark.sql import SparkSession, functions as F
from src.features.transforms import CATEGORICAL

REQUIRED = {"customerID", "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Churn", *CATEGORICAL}


def process(raw_path: str, output_path: str) -> dict:
    spark = SparkSession.builder.master("local[2]").appName("telco-churn").config("spark.sql.shuffle.partitions", "4").getOrCreate()
    try:
        raw = spark.read.option("header", True).option("quote", '"').csv(raw_path)
        missing = REQUIRED - set(raw.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        rows = raw.count()
        duplicate_ids = raw.groupBy("customerID").count().filter("count > 1").count()
        if duplicate_ids:
            raise ValueError(f"Duplicate customer IDs: {duplicate_ids}")
        blank_ids = raw.filter(F.col("customerID").isNull() | (F.trim("customerID") == "")).count()
        if blank_ids:
            raise ValueError(f"Blank customer IDs: {blank_ids}")
        invalid_total = raw.filter((F.trim("TotalCharges") != "") & F.expr("try_cast(trim(TotalCharges) as double)").isNull()).count()
        if invalid_total:
            raise ValueError(f"Invalid TotalCharges casts: {invalid_total}")
        invalid_labels = raw.filter(~F.col("Churn").isin("Yes", "No") | F.col("Churn").isNull()).count()
        if invalid_labels:
            raise ValueError(f"Invalid churn labels: {invalid_labels}")
        clean = (raw.withColumn("tenure", F.col("tenure").cast("int"))
                 .withColumn("MonthlyCharges", F.col("MonthlyCharges").cast("double"))
                 .withColumn("SeniorCitizen", F.col("SeniorCitizen").cast("int"))
                 .withColumn("TotalCharges", F.expr("try_cast(trim(TotalCharges) as double)"))
                 .withColumn("target", F.when(F.col("Churn") == "Yes", 1).otherwise(0))
                 .drop("Churn"))
        bad = clean.filter(F.col("customerID").isNull() | F.col("tenure").isNull() | F.col("MonthlyCharges").isNull() | F.col("SeniorCitizen").isNull()).count()
        if bad:
            raise ValueError(f"Invalid ID or numeric casts: {bad}")
        null_counts = {c: clean.filter(F.col(c).isNull() | (F.trim(F.col(c).cast("string")) == "")).count() for c in clean.columns}
        summary = {"rows": rows, "duplicate_ids": duplicate_ids, "invalid_labels": invalid_labels, "null_counts": null_counts,
                   "target_counts": {str(r["target"]): r["count"] for r in clean.groupBy("target").count().collect()},
                   "tenure_churn": {str(r["tenure_band"]): {"customers": r["customers"], "churn_rate": r["churn_rate"]} for r in clean.withColumn("tenure_band", F.floor(F.col("tenure") / 12) * 12).groupBy("tenure_band").agg(F.count("*").alias("customers"), F.avg("target").alias("churn_rate")).collect()},
                   "contract_churn": {r["Contract"]: {"customers": r["customers"], "churn_rate": r["churn_rate"]} for r in clean.groupBy("Contract").agg(F.count("*").alias("customers"), F.avg("target").alias("churn_rate")).collect()},
                   "schema": clean.schema.simpleString()}
        clean.write.mode("overwrite").parquet(output_path)
        report = Path("reports/data_quality.json")
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        return summary
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw/telco.csv")
    parser.add_argument("--output", default="data/processed/telco")
    args = parser.parse_args()
    process(args.raw, args.output)
