#!/usr/bin/env python3
"""
Run inference using saved classifier on features.npz
Usage:
  python scripts/inference.py --project-dir . --features-dir features --model models/classifier_rf.joblib --out reports/predictions.csv
"""
import argparse
from pathlib import Path
import numpy as np
import joblib
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-dir', default='.')
    parser.add_argument('--features-dir', default='features')
    parser.add_argument('--model', default='models/classifier_rf.joblib')
    parser.add_argument('--out', default='reports/predictions.csv')
    args = parser.parse_args()

    PROJ = Path(args.project_dir)
    features_path = PROJ / args.features_dir / 'features.npz'
    model_path = PROJ / args.model
    out_path = PROJ / args.out

    if not features_path.exists():
        raise SystemExit(f'features file not found: {features_path}')
    if not model_path.exists():
        raise SystemExit(f'model file not found: {model_path}')

    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = np.load(features_path, allow_pickle=True)
    uids = data['uids']
    X = data['features']
    y = data['labels']

    clf = joblib.load(model_path)
    preds = clf.predict(X)
    probs = clf.predict_proba(X) if hasattr(clf, 'predict_proba') else None

    df = pd.DataFrame({'uid': uids, 'label': y, 'pred': preds})
    if probs is not None:
        # for binary, take prob of class 1
        if probs.shape[1] == 2:
            df['prob_pos'] = probs[:,1]
        else:
            for i in range(probs.shape[1]):
                df[f'prob_{i}'] = probs[:,i]
    df.to_csv(out_path, index=False)
    print('Saved predictions to', out_path)


if __name__ == '__main__':
    main()
