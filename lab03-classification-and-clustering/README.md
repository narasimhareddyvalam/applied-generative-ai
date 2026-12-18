# Lab 3: Classification and Clustering

Two problems about the difference between supervised and unsupervised learning: when the data
comes with the right answers, a model learns from them; when it doesn't, the algorithm has to
find the groups on its own.

**Report:** [report.pdf](report.pdf), my full write-up for this lab with the approach, results and output screenshots.

## Problem 1: Iris classification (supervised)

[`problem1-iris-classification/iris_classification.py`](problem1-iris-classification/iris_classification.py)

Predict the species of an iris flower (setosa, versicolor or virginica) from four measurements:
sepal length and width, petal length and width. The 150 flowers come from scikit-learn's built-in
`load_iris()` and are split 75/25 into 112 for training and 38 for testing (`random_state=0`, so
every run uses the same split).

An `IrisLab` class loads and splits the data, then trains four models in one loop:

| Model | Test score |
|---|---|
| K-nearest neighbors (k = 3) | 0.97 |
| Support vector machine | 0.97 |
| Linear regression | 0.89 |
| Gaussian naive Bayes | 1.00 |

Linear regression scores lower because it isn't a classifier: it predicts values like 0.8 or 1.7
rather than a class, and its `score()` reports R² rather than accuracy. It is included to show
that difference.

## Problem 2: Customer segmentation (unsupervised)

[`problem2-customer-segmentation/customer_segmentation.py`](problem2-customer-segmentation/customer_segmentation.py)

Group 300 customers by annual income and spending score (`data.csv`) when nobody has labelled
them. A `CustomerGroups` class scales both columns with `StandardScaler`, runs k-means with
4 clusters, counts the customers in each group and draws them, saving the chart to `output.png`.

![Four customer groups by income and spending score](problem2-customer-segmentation/output.png)

The groups come out at 76, 75, 74 and 75 customers. Scaling matters: income is in the tens of
thousands and the spending score is under 100, so without scaling k-means splits the customers by
income alone, into four vertical stripes. The chart plots the real incomes so it stays readable.

## Running

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd problem1-iris-classification && ../.venv/bin/python iris_classification.py && cd ..
cd problem2-customer-segmentation && ../.venv/bin/python customer_segmentation.py
```
