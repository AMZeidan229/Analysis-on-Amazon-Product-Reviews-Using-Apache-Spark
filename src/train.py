"""Step 2: build TF-IDF features, tune, train and evaluate both models."""
import argparse
import csv
import json
import os
import time

from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, NaiveBayes
from pyspark.ml.feature import IDF, CountVectorizer, StopWordsRemover, Tokenizer
from pyspark.sql import functions as F

from common import get_spark

SEED = 42
KEEP = {"not", "no", "nor", "never", "very", "too"}


def feature_pipeline(vocab):
    stop = [w for w in StopWordsRemover.loadDefaultStopWords("english") if w not in KEEP]
    return Pipeline(stages=[
        Tokenizer(inputCol="clean", outputCol="words"),
        StopWordsRemover(inputCol="words", outputCol="filtered", stopWords=stop),
        CountVectorizer(inputCol="filtered", outputCol="tf", vocabSize=vocab, minDF=5),
        IDF(inputCol="tf", outputCol="features"),
    ])


def features(model, df):
    out = model.transform(df).select("label", "clean", "features").persist(StorageLevel.DISK_ONLY)
    out.count()  # do the work now, so it is not counted in model training time
    return out


def make(name, value):
    if name == "LogisticRegression":
        return LogisticRegression(regParam=value, maxIter=50)
    return NaiveBayes(smoothing=value)


def metrics(pred):
    c = {(int(r["label"]), int(r["prediction"])): r["count"]
         for r in pred.groupBy("label", "prediction").count().collect()}
    tp, tn = c.get((1, 1), 0), c.get((0, 0), 0)
    fp, fn = c.get((0, 1), 0), c.get((1, 0), 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": (tp + tn) / (tp + tn + fp + fn), "precision": precision,
            "recall": recall, "f1": f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def save_result(path, row):
    """Write each result at once, so a crash does not lose earlier ones."""
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            rows = [r for r in csv.DictReader(f)
                    if (r["model"], float(r["fraction"])) != (row["model"], row["fraction"])]
    rows.append(row)
    rows.sort(key=lambda r: (float(r["fraction"]), r["model"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="output")
    p.add_argument("--vocab", type=int, default=30000)
    p.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.5, 1.0])
    p.add_argument("--tune", action="store_true", help="repeat the tuning step")
    args = p.parse_args()
    spark = get_spark("train")

    train = spark.read.parquet(f"{args.out}/train.parquet")
    test = spark.read.parquet(f"{args.out}/test.parquet")
    fit_part, valid_part = train.randomSplit([0.9, 0.1], seed=SEED)

    # Best values found on the validation set in the first tuning run
    best = {"LogisticRegression": 0.1, "NaiveBayes": 2.0}

    # Tuning: use 10% of the training part and the validation set (never the test set)
    if args.tune:
        small = fit_part.sample(fraction=0.1, seed=SEED)
        fm = feature_pipeline(args.vocab).fit(small)
        a, b = features(fm, small), features(fm, valid_part)
        tuning = []
        for name, grid in [("LogisticRegression", [0.001, 0.01, 0.1]), ("NaiveBayes", [0.5, 1.0, 2.0])]:
            scores = []
            for value in grid:
                f1 = metrics(make(name, value).fit(a).transform(b))["f1"]
                scores.append((f1, value))
                tuning.append({"model": name, "value": value, "valid_f1": f1})
                print(f"tuning {name} value={value} F1={f1:.4f}", flush=True)
            best[name] = max(scores)[1]
        a.unpersist()
        b.unpersist()
        with open(f"{args.out}/tuning.json", "w") as f:
            json.dump(tuning, f, indent=2)

    # Data size experiment
    for fraction in args.fractions:
        part = fit_part if fraction >= 1 else fit_part.sample(fraction=fraction, seed=SEED)
        start = time.time()
        fm = feature_pipeline(args.vocab).fit(part)
        tr = features(fm, part)
        feature_time = time.time() - start
        te = features(fm, test)
        n = tr.count()
        for name in best:
            start = time.time()
            model = make(name, best[name]).fit(tr)
            train_time = time.time() - start
            pred = model.transform(te)
            row = {"model": name, "fraction": fraction, "train_rows": n,
                   "feature_seconds": round(feature_time, 1), "train_seconds": round(train_time, 1),
                   **metrics(pred)}
            save_result(f"{args.out}/results.csv", row)
            print(row, flush=True)
            if fraction == max(args.fractions):
                if name == "LogisticRegression":
                    vocab = fm.stages[2].vocabulary
                    pairs = sorted(zip(vocab, model.coefficients.toArray()), key=lambda x: x[1])
                    with open(f"{args.out}/top_words.json", "w") as f:
                        json.dump({"negative": [(w, float(v)) for w, v in pairs[:15]],
                                   "positive": [(w, float(v)) for w, v in pairs[-15:][::-1]]}, f, indent=2)
                    wrong = (pred.filter(F.col("label") != F.col("prediction"))
                             .select("label", "prediction", "clean").limit(20).collect())
                    with open(f"{args.out}/errors.csv", "w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["true_label", "predicted", "review"])
                        w.writerows([[r["label"], int(r["prediction"]), r["clean"]] for r in wrong])
                    fm.write().overwrite().save(f"{args.out}/model/features")
                    model.write().overwrite().save(f"{args.out}/model/logreg")
        tr.unpersist()

    spark.stop()


if __name__ == "__main__":
    main()