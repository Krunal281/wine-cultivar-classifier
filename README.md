# Wine Cultivar Classification — Set B

Educational AI/ML campus recruitment project. Predict one of three cultivars (IDs 0, 1, 2) from 13 chemical measurements. No external dataset download, GPU, API key or neural network required.

## Setup and run

Tested with Python 3.13.5. Use Python 3.13 (64-bit) with the pinned dependencies for the same environment. The assignment permits Python 3.10 or later; these particular pins require a newer Python than 3.10.

In Windows PowerShell, open the extracted project directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe predict.py 14.23 1.71 2.43 15.6 127 2.8 3.06 0.28 2.29 5.64 1.04 3.92 1065
```

On macOS/Linux, use `python3.13 -m venv .venv` and replace the Windows executable with `.venv/bin/python`. Run training before prediction if you use a different library environment; serialized scikit-learn models are not guaranteed to work across versions. Only load trusted joblib files.

## Task 1 — Data exploration

Source: scikit-learn's `load_wine(as_frame=True)` dataset, [official documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html). Original dataset: [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine).

178 samples, 13 input columns plus target (178 × 14 DataFrame). Class counts: 0 = 59, 1 = 71, 2 = 48. No missing values or duplicate rows were found. The code checks for conflicting labels among identical measurements, then removes exact duplicate rows before splitting (none removed). Full dataset counts and schema are inspected for integrity; feature plots, class means and descriptive statistics use the training data to avoid using test patterns to choose a model.

Three plotted chemical features: alcohol, flavanoids and color intensity. These are potentially discriminating, not guaranteed causal predictors. All 13 features are retained. Two observations from training class means:

1. Class 0 has mean flavanoids 2.93 versus 0.78 in class 2. This suggests flavanoids could help distinguish the cultivars.
2. Mean color intensity is 7.39 in class 2 versus 2.98 in class 1. This suggests color intensity may help distinguish those classes.

A correlation heatmap and class-balance plot are generated under `results/`. Correlation alone does not prove causation or predictive importance.

## Task 2 — Preprocessing and split

80/20 stratified split with random_state=42: 142 training and 36 test samples. Stratification preserves class proportions. StandardScaler transforms each feature using z = (x - training mean) / training standard deviation. KNN compares distances, so large-scale features like proline could otherwise dominate smaller-scale features. The scaler is inside every pipeline, fitted separately on each CV training fold and then on the final training set. The test set is never used to fit the scaler or choose hyperparameters.

## Task 3 — Models and cross-validation

The assignment names KNN but does not explicitly name the second classifier or baseline; we use Logistic Regression and a most-frequent DummyClassifier. KNN uses Euclidean distance (default Minkowski p=2) and votes among k nearest training points. Logistic Regression learns linear class scores and converts them into probabilities (softmax for three classes). The dummy baseline always predicts the most frequent training label.

Five-fold StratifiedKFold, shuffle=True, random_state=42, on the training set only. Scores from the tested environment:

| Model | Mean CV accuracy | Mean CV macro F1 |
|---|---:|---:|
| Dummy | 40.12% | 19.09% |
| KNN (k=3) | 93.69% | 93.87% |
| KNN (k=5) | 95.07% | 95.12% |
| Logistic Regression | 97.91% | 97.96% |

Selection rule: highest mean CV macro F1, with stable model order for exact ties. Logistic Regression wins. The held-out results confirm its performance; they are not used to choose another model, following the common assessment condition that the test set is for final evaluation only.

## Task 4 — Final test evaluation

Test accuracy: 97.22% (35/36). Macro F1: 97.10%. Per-class metrics rounded to two decimals:

| Cultivar | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0 | 1.00 | 1.00 | 1.00 | 12 |
| 1 | 0.93 | 1.00 | 0.97 | 14 |
| 2 | 1.00 | 0.90 | 0.95 | 10 |

Confusion matrix (actual rows, predicted columns, IDs 0–2):

```
12  0  0
 0 14  0
 0  1  9
```

One class-2 sample is predicted as class 1. Class-2 recall is 9/10. Accuracy is all correct predictions divided by all predictions. Precision is TP/(TP+FP); recall is TP/(TP+FN); F1 is the harmonic mean of precision and recall. Macro F1 averages the three class F1 scores equally regardless of class size. Accuracy weights samples equally, not classes. A test set of only 36 means one additional error changes accuracy by 2.78 percentage points. High results on this small dataset do not guarantee generalization to other regions, years or lab methods.

## Task 5 — Serialization and inference

`model.joblib` holds the fitted StandardScaler and Logistic Regression in one pipeline. `predict.py` returns a cultivar ID and all three estimated probabilities. It checks exact length, numeric conversion, and rejects NaN/infinity. Valid measurement ranges and laboratory units are not verified; probabilities are not independently calibrated.

Input order (must match exactly):

1. alcohol
2. malic_acid
3. ash
4. alcalinity_of_ash
5. magnesium
6. total_phenols
7. flavanoids
8. nonflavanoid_phenols
9. proanthocyanins
10. color_intensity
11. hue
12. od280/od315_of_diluted_wines
13. proline

The example above is a dataset row for demonstration, not an independent accuracy test. Expected result: cultivar 0, probabilities approximately 99.97%, 0.03%, 0.00% (rounded).

## Special reasoning question

Without scaling, a feature measured in larger numerical units can dominate KNN distances and change the nearest neighbors, potentially changing the predicted class. StandardScaler compensates for a consistent unit change when both training and inference use the same units and the scaler is refitted accordingly. If only a new sample's color intensity is entered in different units, the saved scaler still expects the original units: its transformed value can be wrong and prediction can change, even for Logistic Regression. Use the same feature definitions and units at training and inference.

## Task 6 — Files and reproducibility

- `train.py`: EDA, pipelines, cross-validation, model selection, test evaluation, serialization.
- `predict.py`: validated command-line inference.
- `requirements.txt`: pinned direct dependencies.
- `model.joblib`: trained pipeline (generated by train.py).
- `example_input.txt`: valid feature values in required order.
- `results/`: four plots, model comparison, statistics, class means and final metrics.

No optional FastAPI bonus implemented; the required CLI is complete. Scores may vary slightly with environments and versions.

## References and AI assistance

Dataset and library APIs: [scikit-learn documentation](https://scikit-learn.org/stable/), [UCI Wine dataset](https://archive.ics.uci.edu/dataset/109/wine). Assessment requirements: provided Set B candidate assignment, 23 November 2026.

Substantive AI assistance: ChatGPT was used to compare assessment options, draft the training and prediction scripts and documentation, and execute the initial training and inference checks. The candidate should review the code, independently rerun it, verify the results, and be able to explain all parts before submitting. Update this disclosure to reflect any subsequent work or assistance accurately.
