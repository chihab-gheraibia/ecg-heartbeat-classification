"""
SHAP-based explainability utilities for ECG classification models.
"""

import numpy as np
import matplotlib.pyplot as plt
import shap


def compute_shap_multiclass(
    model,
    X_sample: np.ndarray,
    n_classes: int = 5
) -> np.ndarray:
    """
    Compute SHAP values for a multi-class tree model.

    Parameters
    ----------
    model : fitted tree-based classifier
    X_sample : np.ndarray of shape (n_samples, n_features)
    n_classes : int

    Returns
    -------
    np.ndarray of shape (n_samples, n_features, n_classes)
    """
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    return np.array(shap_values).transpose(1, 2, 0)  # → (samples, feats, classes)


def compute_shap_binary(model, X_sample: np.ndarray) -> np.ndarray:
    """
    Compute SHAP values for a binary tree model.

    Returns
    -------
    np.ndarray of shape (n_samples, n_features, 2)
    """
    explainer   = shap.TreeExplainer(model)
    shap_values = np.array(explainer.shap_values(X_sample))
    # shap_values: (2, n_samples, n_features) → transpose
    return shap_values.transpose(1, 2, 0)


def plot_feature_importance(
    shap_values: np.ndarray,
    feature_names: list,
    class_names: list,
    colors: list,
    save_path: str = None
) -> None:
    """
    Plot mean |SHAP| per class as horizontal bar charts.

    Parameters
    ----------
    shap_values : np.ndarray of shape (n_samples, n_features, n_classes)
    feature_names : list of str
    class_names : list of str
    colors : list of color strings
    save_path : str, optional
    """
    n_classes = len(class_names)
    fig, axes = plt.subplots(1, n_classes, figsize=(5 * n_classes, 6))
    fig.suptitle('SHAP Mean |Value| per Class', fontsize=14, fontweight='bold')

    for cls in range(n_classes):
        shap_cls = np.abs(shap_values[:, :, cls]).mean(axis=0)
        sorted_i = np.argsort(shap_cls)[::-1]
        axes[cls].barh(
            [feature_names[i] for i in sorted_i],
            shap_cls[sorted_i],
            color=colors[cls]
        )
        axes[cls].set_title(class_names[cls], fontweight='bold')
        axes[cls].invert_yaxis()
        if cls > 0:
            axes[cls].set_yticklabels([])

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved → {save_path}")
    plt.show()


def plot_timestep_importance(
    shap_abnormal: np.ndarray,
    mean_normal: np.ndarray,
    mean_abnormal: np.ndarray,
    save_path: str = None
) -> None:
    """
    Plot ECG signal overlaid with SHAP timestep importance.

    Highlights which part of the heartbeat the model focuses on
    (P-wave, QRS complex, T-wave).

    Parameters
    ----------
    shap_abnormal : np.ndarray of shape (n_timesteps,)
        Mean absolute SHAP value per timestep for the Abnormal class.
    mean_normal : np.ndarray of shape (n_timesteps,)
    mean_abnormal : np.ndarray of shape (n_timesteps,)
    save_path : str, optional
    """
    x = np.arange(len(shap_abnormal))

    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax1.plot(x, mean_normal,   color='#2ecc71', label='Mean Normal',   linewidth=2)
    ax1.plot(x, mean_abnormal, color='#e74c3c', label='Mean Abnormal', linewidth=2)
    ax1.set_ylabel('ECG Amplitude')
    ax1.set_xlabel('ECG Timestep')
    ax1.legend(loc='upper left')

    ax2 = ax1.twinx()
    ax2.fill_between(x, shap_abnormal, alpha=0.25,
                     color='purple', label='SHAP importance')
    ax2.set_ylabel('Mean |SHAP value|', color='purple')
    ax2.tick_params(axis='y', labelcolor='purple')
    ax2.legend(loc='upper right')

    # Annotate ECG regions
    for xpos, label in [(5, 'P-wave'), (30, 'QRS'), (115, 'T-wave')]:
        ax1.axvline(xpos, color='gray', linestyle='--', alpha=0.5)
        ax1.text(xpos + 1, ax1.get_ylim()[1] * 0.95, label,
                 fontsize=9, color='gray')

    fig.suptitle(
        'ECG Signal vs SHAP Importance — Where the Model Looks (PTB)',
        fontweight='bold'
    )
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved → {save_path}")
    plt.show()
