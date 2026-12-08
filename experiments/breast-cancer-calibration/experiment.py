"""Reproducible evaluation of malignant-class probabilities on UCI WDBC."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def dataset_split(seed=42):
    data = load_breast_cancer()
    target = (data.target == 0).astype(int)
    train, test = train_test_split(np.arange(len(target)), test_size=0.25, stratify=target, random_state=seed)
    return data.data, target, train, test


def evaluate(target, probabilities):
    return {'roc_auc': float(roc_auc_score(target, probabilities)),
            'average_precision': float(average_precision_score(target, probabilities)),
            'brier_score': float(brier_score_loss(target, probabilities)),
            'log_loss': float(log_loss(target, probabilities)),
            'confusion_matrix_at_0.5': confusion_matrix(target, probabilities >= 0.5, labels=[0, 1]).tolist()}


def run(output, seed=42):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    features, target, train, test = dataset_split(seed)
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=seed))
    models = {'prevalence_baseline': DummyClassifier(strategy='prior'),
              'logistic_regression': baseline,
              'sigmoid_calibrated': CalibratedClassifierCV(
                  make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=seed)),
                  method='sigmoid', cv=StratifiedKFold(5, shuffle=True, random_state=seed))}
    report = {'seed': seed, 'positive_class': 'malignant', 'train_rows': train.tolist(),
              'test_rows': test.tolist(), 'models': {}}
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot([0, 1], [0, 1], '--', color='gray', label='Perfect calibration')
    predictions = []
    for name, model in models.items():
        model.fit(features[train], target[train])
        probabilities = model.predict_proba(features[test])[:, 1]
        report['models'][name] = evaluate(target[test], probabilities)
        observed, predicted = calibration_curve(target[test], probabilities, n_bins=8, strategy='uniform')
        axis.plot(predicted, observed, 'o-', label=name)
        predictions.append(probabilities)
    axis.set(xlabel='Mean predicted probability of malignancy', ylabel='Observed malignant fraction',
             title='WDBC held-out reliability diagram', xlim=(0, 1), ylim=(0, 1))
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / 'calibration.png', dpi=160)
    plt.close(figure)
    np.savetxt(output / 'predictions.csv', np.column_stack([test, target[test], *predictions]),
               delimiter=',', header='row,label,' + ','.join(models), comments='')
    (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='results')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.seed)['models'], indent=2))
