import json
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, classification_report, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import DATA_PROCESSED, MODELS_DIR, OUTPUTS_DIR, RANDOM_STATE, TARGET, ID_COL
from data_prep import load_data, prepare_data
from features import FEATURES_NUM, FEATURES_CAT
from utils import save_json


def build_preprocessor(scale_numeric=True):
    num_steps = [('imputer', SimpleImputer(strategy='median'))]
    if scale_numeric:
        num_steps.append(('scaler', StandardScaler()))
    numeric_transformer = Pipeline(steps=num_steps)
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore')),
    ])
    return ColumnTransformer([
        ('num', numeric_transformer, FEATURES_NUM),
        ('cat', categorical_transformer, FEATURES_CAT),
    ])


def make_candidates(pos_weight: float):
    return {
        'logistic': Pipeline([
            ('preprocessor', build_preprocessor(scale_numeric=True)),
            ('model', LogisticRegression(max_iter=3000, class_weight='balanced', C=1.2)),
        ]),
        'random_forest': Pipeline([
            ('preprocessor', build_preprocessor(scale_numeric=False)),
            ('model', RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=8,
                class_weight='balanced_subsample',
                random_state=RANDOM_STATE,
                n_jobs=1,
            )),
        ]),
        'xgboost': Pipeline([
            ('preprocessor', build_preprocessor(scale_numeric=False)),
            ('model', XGBClassifier(
                n_estimators=350,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.80,
                reg_lambda=2.0,
                min_child_weight=2,
                objective='binary:logistic',
                eval_metric='aucpr',
                scale_pos_weight=pos_weight,
                random_state=RANDOM_STATE,
                n_jobs=1,
            )),
        ]),
    }


def select_threshold(y_true, y_prob, min_precision=0.85):
    thresholds = np.linspace(0.20, 0.95, 151)
    best = None
    fallback = None
    for thr in thresholds:
        pred = (y_prob >= thr).astype(int)
        precision = precision_score(y_true, pred, zero_division=0)
        recall = recall_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)
        row = {'threshold': float(thr), 'precision': float(precision), 'recall': float(recall), 'f1': float(f1)}
        if fallback is None or row['precision'] > fallback['precision'] or (row['precision'] == fallback['precision'] and row['recall'] > fallback['recall']):
            fallback = row
        if precision >= min_precision:
            if best is None or recall > best['recall'] or (recall == best['recall'] and f1 > best['f1']):
                best = row
    return best or fallback


def evaluate(y_true, y_prob, threshold):
    pred = (y_prob >= threshold).astype(int)
    return {
        'roc_auc': float(roc_auc_score(y_true, y_prob)),
        'pr_auc': float(average_precision_score(y_true, y_prob)),
        'precision': float(precision_score(y_true, pred, zero_division=0)),
        'recall': float(recall_score(y_true, pred, zero_division=0)),
        'f1': float(f1_score(y_true, pred, zero_division=0)),
        'classification_report': classification_report(y_true, pred, zero_division=0),
    }


def main():
    df = prepare_data(load_data())
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PROCESSED / 'train_dataset.csv', index=False)

    X = df[FEATURES_NUM + FEATURES_CAT]
    y = df[TARGET]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full, y_train_full, test_size=0.25, random_state=RANDOM_STATE, stratify=y_train_full
    )

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    candidates = make_candidates(pos_weight)

    leaderboard = []
    best_name, best_pipe, best_valid_auc = None, None, -1
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        valid_prob = pipe.predict_proba(X_valid)[:, 1]
        valid_auc = roc_auc_score(y_valid, valid_prob)
        valid_pr = average_precision_score(y_valid, valid_prob)
        leaderboard.append({'model': name, 'valid_roc_auc': float(valid_auc), 'valid_pr_auc': float(valid_pr)})
        if valid_auc > best_valid_auc:
            best_name, best_pipe, best_valid_auc = name, pipe, valid_auc

    threshold_info = select_threshold(y_valid, best_pipe.predict_proba(X_valid)[:, 1], min_precision=0.85)
    threshold = threshold_info['threshold']

    # Refit best model on train_full for stronger final generalization
    best_pipe.fit(X_train_full, y_train_full)
    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    metrics = evaluate(y_test, test_prob, threshold)
    metrics['selected_model'] = best_name
    metrics['selected_threshold'] = threshold
    metrics['threshold_selection'] = threshold_info
    metrics['leaderboard'] = leaderboard

    joblib.dump(best_pipe, MODELS_DIR / 'visa3x_model.pkl')
    save_json(metrics, MODELS_DIR / 'model_metrics.json')
    with open(OUTPUTS_DIR / 'scoring_report.txt', 'w', encoding='utf-8') as f:
        f.write(json.dumps(metrics, ensure_ascii=False, indent=2))

    print('[OK] Training completed')
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
