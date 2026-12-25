"""Step 1: clean the raw CSV files and save them as Parquet."""
import argparse
import json
import os

from pyspark.sql import functions as F

from common import get_spark


def load(spark, path):
    # The files have no header: class (1 = negative, 2 = positive), title, text
    return (spark.read
            .option("quote", '"').option("escape", '"')
            .schema("polarity INT, title STRING, text STRING")
            .csv(path))


def clean(df):
    text = F.lower(F.concat_ws(" ", "title", "text"))
    for pattern, new in [
        (r"\\n", " "),              # literal "\n" inside reviews
        (r"<[^>]+>", " "),          # HTML tags
        (r"http\S+|www\.\S+", " "), # links
        ("\u2019", "'"),            # curly apostrophe
        (r"\bcan't\b", "can not"),
        (r"\bwon't\b", "will not"),
        (r"n't\b", " not"),         # isn't -> is not
        (r"[^a-z\s]", " "),         # punctuation and digits
        (r"\s+", " "),
    ]:
        text = F.regexp_replace(text, pattern, new)
    return (df.filter(F.col("polarity").isin(1, 2))  # drop missing/bad labels
            .select((F.col("polarity") - 1).alias("label"), F.trim(text).alias("clean"))
            .filter(F.col("clean") != ""))           # drop empty reviews


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="output")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    spark = get_spark("prepare")
    stats = {}

    raw_train = load(spark, f"{args.data}/train.csv")
    raw_test = load(spark, f"{args.data}/test.csv")
    stats["raw_train"] = raw_train.count()
    stats["raw_test"] = raw_test.count()
    stats["missing_title_train"] = raw_train.filter(F.col("title").isNull()).count()
    stats["missing_text_train"] = raw_train.filter(F.col("text").isNull()).count()

    test = clean(raw_test)
    train = clean(raw_train)
    stats["train_after_empty_removed"] = train.count()

    train = train.dropDuplicates(["clean"])
    stats["train_after_duplicates_removed"] = train.count()

    # Outliers: reviews with fewer than 3 words carry very little information
    train = train.filter(F.size(F.split("clean", " ")) >= 3)
    stats["train_after_short_removed"] = train.count()

    # Stop test reviews from also appearing in training (data leakage)
    train = train.join(test.select("clean"), on="clean", how="left_anti")

    train.write.mode("overwrite").parquet(f"{args.out}/train.parquet")
    test.write.mode("overwrite").parquet(f"{args.out}/test.parquet")

    saved = spark.read.parquet(f"{args.out}/train.parquet")
    stats["final_train"] = saved.count()
    stats["final_test"] = spark.read.parquet(f"{args.out}/test.parquet").count()
    stats["final_train_per_class"] = {str(r["label"]): r["count"] for r in saved.groupBy("label").count().collect()}

    with open(f"{args.out}/preprocessing_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
