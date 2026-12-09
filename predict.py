"""Predict the cultivar from 13 numeric measurements in dataset order."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def predict(values):
    if isinstance(values, (str, bytes)):
        raise ValueError('Provide a sequence of 13 numbers.')
    try:
        array = np.asarray(values, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError('All 13 measurements must be numeric.') from exc
    if array.shape != (13,):
        raise ValueError('Exactly 13 measurements are required.')
    if not np.isfinite(array).all():
        raise ValueError('Missing, NaN and infinite measurements are not allowed.')
    model = joblib.load(ROOT / 'model.joblib')
    sample = pd.DataFrame([array], columns=model.feature_names_in_)
    label = int(model.predict(sample)[0])
    probabilities = model.predict_proba(sample)[0]
    return label, {int(c): float(p) for c, p in zip(model.classes_, probabilities)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('values', nargs=13, type=float, metavar='NUMBER')
    args = parser.parse_args()
    try:
        label, probabilities = predict(args.values)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(f'Predicted cultivar: {label}')
    for cultivar, probability in probabilities.items():
        print(f'Cultivar {cultivar}: {probability:.2%}')
