"""Set B: Train and evaluate a wine cultivar classifier."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'


def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    OUT.mkdir(exist_ok=True)
    # Task 1: Load and inspect data. Check duplicates before splitting.
    wine = load_wine(as_frame=True)
    df = wine.frame.copy()
    print('First 10 rows:\n', df.head(10).to_string())
    print('Shape:', df.shape, '\nClasses:', dict(enumerate(wine.target_names)))
    print('Missing values:\n', df.isna().sum().to_string())
    print('Duplicate rows:', df.duplicated().sum())
    print('Class counts:\n', df.target.value_counts().sort_index())
    # Identical feature vectors with conflicting labels would need investigation.
    if df.groupby(list(wine.feature_names))['target'].nunique().gt(1).any():
        raise ValueError('Conflicting labels for identical features')
    df = df.drop_duplicates().reset_index(drop=True)
    X = df.drop(columns='target')
    y = df['target']

    # Task 2: Hold out the test set before model-related exploration.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    print('Train/test sizes:', len(X_train), len(X_test))
    train = X_train.assign(target=y_train)
    print('Training statistics:\n', X_train.describe().round(3).to_string())
    X_train.describe().to_csv(OUT / 'training_statistics.csv')
    train.head(10).to_csv(OUT / 'example_training_rows.csv', index=False)
    means = train.groupby('target').mean()
    print('Training class means:\n', means.round(3).to_string())
    means.to_csv(OUT / 'class_feature_means.csv')
    plt.figure(figsize=(5, 4))
    sns.countplot(data=train, x='target', hue='target', legend=False)
    plt.title('Training cultivar distribution')
    save_plot('class_distribution.png')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, feature in zip(axes, ['alcohol', 'flavanoids', 'color_intensity']):
        sns.histplot(data=train, x=feature, hue='target', element='step',
                     stat='count', common_norm=False, bins=12, ax=ax)
    save_plot('chemical_distributions.png')
    plt.figure(figsize=(12, 9))
    sns.heatmap(X_train.corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
    plt.title('Training feature correlations')
    save_plot('correlation_heatmap.png')

    # Task 3: Scaling happens INSIDE each fold's pipeline.
    models = {
        'Dummy': Pipeline([('scaler', StandardScaler()),
                           ('model', DummyClassifier(strategy='most_frequent'))]),
        'KNN (k=3)': Pipeline([('scaler', StandardScaler()),
                               ('model', KNeighborsClassifier(n_neighbors=3))]),
        'KNN (k=5)': Pipeline([('scaler', StandardScaler()),
                               ('model', KNeighborsClassifier(n_neighbors=5))]),
        'Logistic Regression': Pipeline([('scaler', StandardScaler()),
                                         ('model', LogisticRegression(max_iter=1000, random_state=42))]),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X_train, y_train, cv=cv,
                                scoring=['accuracy', 'f1_macro'])
        rows.append({'model': name,
                     'cv_accuracy': scores['test_accuracy'].mean(),
                     'cv_macro_f1': scores['test_f1_macro'].mean(),
                     'cv_macro_f1_std': scores['test_f1_macro'].std()})
    comparison = pd.DataFrame(rows).sort_values('cv_macro_f1', ascending=False,
                                                kind='stable')
    comparison.to_csv(OUT / 'model_comparison.csv', index=False)
    print('\nCross-validation:\n', comparison.to_string(index=False))
    # Select using CV only; never use held-out scores to tune models.
    best_name = comparison.iloc[0]['model']
    best = models[best_name]
    best.fit(X_train, y_train)

    # Task 4: Final evaluation on untouched test data.
    predictions = best.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average='macro')
    report = classification_report(y_test, predictions, labels=[0, 1, 2],
                                   target_names=wine.target_names, zero_division=0)
    cm = confusion_matrix(y_test, predictions, labels=[0, 1, 2])
    summary = (f'Selected model: {best_name}\nTest accuracy: {accuracy:.4f}\n'
               f'Test macro F1: {macro_f1:.4f}\n\n{report}\nConfusion matrix:\n{cm}\n'
               f'Correct predictions: {(predictions == y_test).sum()} / {len(y_test)}\n')
    print('\n' + summary)
    (OUT / 'test_metrics.txt').write_text(summary, encoding='utf-8')
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.xlabel('Predicted cultivar')
    plt.ylabel('Actual cultivar')
    plt.title(f'Test confusion matrix: {best_name}')
    save_plot('confusion_matrix.png')

    # Task 5: Persist both fitted scaling and classifier in one file.
    joblib.dump(best, ROOT / 'model.joblib')
    print('Saved model.joblib')


if __name__ == '__main__':
    main()
