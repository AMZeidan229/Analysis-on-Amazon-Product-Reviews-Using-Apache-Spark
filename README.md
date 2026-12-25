# Sentiment Analysis of Amazon Reviews with Apache Spark

CSCI461 Introduction to Big Data project. Predicts whether a review is positive or negative
and measures how F1-score and training time change with 10%, 50% and 100% of the data.

## Data
Download from https://www.kaggle.com/datasets/yacharki/amazon-reviews-for-sa-binary-negative-positive-csv
and put `train.csv` and `test.csv` in `data/`. The data is not included in this repository.

## Run
    docker compose build
    docker compose run --rm spark python src/prepare.py
    docker compose run --rm spark python src/train.py --tune --fractions 0.1
    docker compose run --rm spark python src/train.py --fractions 0.5
    docker compose run --rm spark python src/train.py --fractions 1.0
    docker compose run --rm spark python src/plots.py

Results and figures are written to `output/`. If memory runs out, set `DRIVER_MEMORY` (default `6g`).

## Results (full training data)
| Model | Accuracy | F1 |
|---|---|---|
| Logistic Regression | 0.9047 | 0.9054 |
| Naive Bayes | 0.8334 | 0.8314 |

## Ethics and limitations
No attempt is made to identify reviewers. 3-star reviews are excluded, so there is no neutral class.
The models can miss sarcasm and mixed opinions, and should not be used to judge individual people.

## Jupyter
    docker compose up --build jupyter
Open the `http://127.0.0.1:8888/lab?token=...` link printed in the terminal, then open
`notebooks/sentiment_analysis.ipynb`. Press Ctrl+C in the terminal to stop.
