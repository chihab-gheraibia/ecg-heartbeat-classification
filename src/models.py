"""
Model training and evaluation utilities for ECG classification.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report, f1_score, roc_auc_score, confusion_matrix
)
import xgboost as xgb
import joblib


def get_sample_weights(y: np.ndarray) -> np.ndarray:
    """Compute per-sample weights to handle class imbalance."""
    classes = np.unique(y)
    weights = compute_class_weight('balanced', classes=classes, y=y)
    weight_dict = dict(zip(classes, weights))
    return np.array([weight_dict[label] for label in y])


def train_random_forest(X_train, y_train, **kwargs) -> RandomForestClassifier:
    """
    Train a Random Forest with balanced class weights.

    Parameters
    ----------
    X_train : array-like
    y_train : array-like
    **kwargs : additional parameters passed to RandomForestClassifier

    Returns
    -------
    Fitted RandomForestClassifier
    """
    params = dict(
        n_estimators=200,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    params.update(kwargs)
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train, **kwargs) -> xgb.XGBClassifier:
    """
    Train an XGBoost classifier with sample weights for imbalance.

    Parameters
    ----------
    X_train : array-like
    y_train : array-like
    **kwargs : additional parameters passed to XGBClassifier

    Returns
    -------
    Fitted XGBClassifier
    """
    params = dict(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1
    )
    params.update(kwargs)
    model = xgb.XGBClassifier(**params)
    sample_weights = get_sample_weights(y_train)
    model.fit(X_train, y_train, sample_weight=sample_weights)
    return model


def evaluate_multiclass(model, X_test, y_test, class_names: list) -> dict:
    """
    Evaluate a multi-class classifier and print a full report.

    Returns
    -------
    dict with keys: macro_f1, weighted_f1, confusion_matrix
    """
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=class_names))
    macro_f1    = f1_score(y_test, y_pred, average='macro')
    weighted_f1 = f1_score(y_test, y_pred, average='weighted')
    print(f"Macro F1    : {macro_f1:.4f}")
    print(f"Weighted F1 : {weighted_f1:.4f}")
    return {
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'y_pred': y_pred
    }


def evaluate_binary(model, X_test, y_test) -> dict:
    """
    Evaluate a binary classifier and print a full report.

    Returns
    -------
    dict with keys: roc_auc, confusion_matrix
    """
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, y_pred,
                                target_names=['Normal', 'Abnormal']))
    roc_auc = roc_auc_score(y_test, y_proba)
    print(f"ROC-AUC : {roc_auc:.4f}")
    return {
        'roc_auc': roc_auc,
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'y_pred': y_pred,
        'y_proba': y_proba
    }


def save_model(model, path: str) -> None:
    """Persist a model to disk using joblib."""
    joblib.dump(model, path)
    print(f"Model saved → {path}")


def load_model(path: str):
    """Load a model from disk."""
    return joblib.load(path)
