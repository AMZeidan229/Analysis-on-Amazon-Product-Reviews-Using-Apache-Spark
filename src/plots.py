"""Step 3: turn the results into figures for the paper."""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save(path):
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="output")
    out = p.parse_args().out
    with open(f"{out}/results.csv") as f:
        rows = list(csv.DictReader(f))
    names = sorted({r["model"] for r in rows})

    for key, label, file in [("f1", "F1-score", "f1_vs_size.png"),
                             ("train_seconds", "Model training time (s)", "time_vs_size.png")]:
        for name in names:
            sel = [r for r in rows if r["model"] == name]
            plt.plot([float(r["fraction"]) * 100 for r in sel], [float(r[key]) for r in sel], "o-", label=name)
        plt.xlabel("Training data used (%)")
        plt.ylabel(label)
        plt.legend()
        save(f"{out}/{file}")

    full = max(float(r["fraction"]) for r in rows)
    for r in [r for r in rows if float(r["fraction"]) == full]:
        m = [[int(r["tn"]), int(r["fp"])], [int(r["fn"]), int(r["tp"])]]
        plt.imshow(m, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                plt.text(j, i, f"{m[i][j]:,}", ha="center", va="center",
                         color="white" if m[i][j] > max(map(max, m)) / 2 else "black")
        plt.xticks([0, 1], ["Negative", "Positive"])
        plt.yticks([0, 1], ["Negative", "Positive"])
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(r["model"])
        save(f"{out}/confusion_{r['model']}.png")

    with open(f"{out}/top_words.json") as f:
        words = json.load(f)
    items = words["negative"] + words["positive"][::-1]
    plt.figure(figsize=(6, 8))
    plt.barh([w for w, _ in items], [v for _, v in items],
             color=["tab:red" if v < 0 else "tab:green" for _, v in items])
    plt.xlabel("Logistic Regression weight")
    save(f"{out}/top_words.png")
    print("Figures saved in", out)


if __name__ == "__main__":
    main()
