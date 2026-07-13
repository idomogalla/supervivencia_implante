import logging
import os

from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import ConfigManager

logger = logging.getLogger(__name__)


def _plots_dir(config: ConfigManager) -> str:
    path = os.path.join(config.RESULTS_PATH, "plots")
    os.makedirs(path, exist_ok=True)
    return path


def _save(fig: plt.Figure, path: str) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roc(
    predicciones: pd.DataFrame,
    config: ConfigManager,
    plots_dir: str,
    member_prob_failure=None,
) -> str:
    y_true = predicciones[config.TARGET_MODEL_VARIABLE].astype(int)
    y_score = predicciones["prob_failure_10y"]
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    fig, ax = plt.subplots(figsize=(7, 5))
    is_ensemble = member_prob_failure is not None and len(member_prob_failure) > 1
    if is_ensemble:
        for member_score in member_prob_failure:
            member_fpr, member_tpr, _ = roc_curve(y_true, member_score)
            ax.plot(member_fpr, member_tpr, color="#6f8f8e", linewidth=1.2, alpha=0.40)
    label = f"Ensamble ROC AUC = {auc:.3f}" if is_ensemble else f"ROC AUC = {auc:.3f}"
    ax.plot(fpr, tpr, color="#2f6f6d", linewidth=2.6, label=label)
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC - falla a 10 años")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="lower right")
    return _save(fig, os.path.join(plots_dir, "01_roc_curve_holdout.png"))


def plot_roc_survival(predicciones: pd.DataFrame, config: ConfigManager, plots_dir: str) -> str:
    y_true = predicciones[config.TARGET_VARIABLE].astype(int)
    y_score = predicciones["prob_survival_10y"]
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color="#2f6f6d", linewidth=2, label=f"ROC AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC - supervivencia a 10 años")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="lower right")
    return _save(fig, os.path.join(plots_dir, "08_roc_curve_supervivencia_holdout.png"))


def plot_pr(
    predicciones: pd.DataFrame,
    config: ConfigManager,
    plots_dir: str,
    member_prob_failure=None,
) -> str:
    y_true = predicciones[config.TARGET_MODEL_VARIABLE].astype(int)
    y_score = predicciones["prob_failure_10y"]
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    average_precision = average_precision_score(y_true, y_score)

    fig, ax = plt.subplots(figsize=(7, 5))
    is_ensemble = member_prob_failure is not None and len(member_prob_failure) > 1
    if is_ensemble:
        for member_score in member_prob_failure:
            member_precision, member_recall, _ = precision_recall_curve(y_true, member_score)
            ax.plot(member_recall, member_precision, color="#c98573", linewidth=1.2, alpha=0.40)
    label = f"Ensamble AP = {average_precision:.3f}" if is_ensemble else f"AP = {average_precision:.3f}"
    ax.plot(
        recall,
        precision,
        color="#b5533c",
        linewidth=2.6,
        label=label,
    )
    ax.set_xlabel("Recall falla")
    ax.set_ylabel("Precision falla")
    ax.set_title("Precision-Recall - falla a 10 años")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="lower left")
    return _save(fig, os.path.join(plots_dir, "02_pr_curve_holdout.png"))


def plot_confusion(predicciones: pd.DataFrame, config: ConfigManager, plots_dir: str) -> str:
    y_true = predicciones[config.TARGET_MODEL_VARIABLE].astype(int)
    y_pred = predicciones["predicted_failure"].astype(int)
    matriz = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5.8, 5))
    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        cbar=False,
        xticklabels=["Supervivencia", "Falla"],
        yticklabels=["Supervivencia", "Falla"],
        ax=ax,
    )
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de confusión - holdout")
    return _save(fig, os.path.join(plots_dir, "03_matriz_confusion_holdout.png"))


def plot_tradeoff(tradeoff: pd.DataFrame, umbral: float, plots_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tradeoff["threshold"], tradeoff["precision_failure"], label="Precision", color="#4d6f8f")
    ax.plot(tradeoff["threshold"], tradeoff["recall_failure"], label="Recall", color="#b5533c")
    ax.plot(tradeoff["threshold"], tradeoff["f1_failure"], label="F1", color="#2f6f6d")
    ax.axvline(umbral, color="#444444", linestyle="--", linewidth=1)
    ax.set_xlabel("Umbral prob_failure_10y")
    ax.set_ylabel("Valor")
    ax.set_title("Tradeoff de umbral - falla")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    return _save(fig, os.path.join(plots_dir, "04_threshold_tradeoff_oof_train_dev.png"))


def _topn_values(total: int, step: int, reference_n: int, threshold_n: int) -> list[int]:
    step = max(int(step), 1)
    bounded_reference_n = min(max(int(reference_n), 1), total) if total > 0 else 0
    candidates = {1, total, bounded_reference_n, int(threshold_n)}
    candidates.update(range(step, total + 1, step))
    return sorted(n for n in candidates if 0 <= n <= total)


def plot_topn_tradeoff(predicciones: pd.DataFrame, config: ConfigManager, plots_dir: str) -> str:
    pred = predicciones.sort_values("prob_failure_10y", ascending=False).reset_index(drop=True)
    total = len(pred)
    configured_reference_n = int(config.TOPN_REFERENCE_N)
    reference_n = min(max(configured_reference_n, 1), total) if total > 0 else 0
    threshold_n = int(predicciones["predicted_failure"].astype(int).sum())
    n_values = _topn_values(total, config.TOPN_STEP, config.TOPN_REFERENCE_N, threshold_n)
    y_true = pred[config.TARGET_MODEL_VARIABLE].astype(int).to_numpy()
    total_positives = int(y_true.sum())
    cumulative_tp = y_true.cumsum()

    rows = []
    for n in n_values:
        tp = int(cumulative_tp[n - 1]) if n > 0 else 0
        precision = tp / n if n > 0 else 0.0
        recall = tp / total_positives if total_positives > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        rows.append(
            {
                "n_selected": n,
                "precision_failure": precision,
                "recall_failure": recall,
                "f1_failure": f1,
            }
        )

    topn = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(topn["n_selected"], topn["precision_failure"], label="Precision", color="#4d6f8f")
    ax.plot(topn["n_selected"], topn["recall_failure"], label="Recall", color="#b5533c")
    ax.plot(topn["n_selected"], topn["f1_failure"], label="F1", color="#2f6f6d")
    ax.axvline(threshold_n, color="#777777", linestyle=":", linewidth=1, label=f"Umbral actual N={threshold_n}")
    ax.set_xlabel("Pacientes marcados como riesgo de falla")
    ax.set_ylabel("Valor")
    ax.set_title("Tradeoff Top-N - falla")
    ax.set_xlim(0, max(total, 1))
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    return _save(fig, os.path.join(plots_dir, "05_topn_tradeoff_holdout.png"))


def plot_importancia(importancia: pd.DataFrame, plots_dir: str, top_n: int = 20) -> str:
    top = importancia.sort_values("gain", ascending=False).head(top_n).copy()
    top = top.sort_values("gain", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["gain"], color="#4d6f8f")
    ax.set_xlabel("Gain")
    ax.set_ylabel("")
    ax.set_title("Importancia de variables LightGBM")
    return _save(fig, os.path.join(plots_dir, "06_importancia_variables.png"))


def plot_shap_direction(shap_resumen: pd.DataFrame, plots_dir: str, top_n: int = 20) -> str:
    top = shap_resumen.sort_values("mean_abs_shap_failure", ascending=False).head(top_n).copy()
    top = top.sort_values("mean_abs_shap_failure", ascending=True)
    color_map = {
        "empuja hacia falla": "#b5533c",
        "empuja hacia supervivencia": "#2f6f6d",
        "neutral": "#777777",
    }
    colors = top["direction"].map(color_map).fillna("#777777")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["mean_abs_shap_failure"], color=colors)
    ax.set_xlabel("Media de |SHAP| hacia falla")
    ax.set_ylabel("")
    ax.set_title("SHAP direccional de variables")
    ax.legend(
        handles=[
            Patch(facecolor=color_map["empuja hacia falla"], label="Promedio hacia falla"),
            Patch(facecolor=color_map["empuja hacia supervivencia"], label="Promedio hacia supervivencia"),
        ],
        frameon=False,
        loc="lower right",
    )
    return _save(fig, os.path.join(plots_dir, "07_shap_direccion_variables.png"))


def eliminar_graficos_obsoletos(plots_dir: str) -> None:
    for filename in [
        "05_importancia_variables.png",
        "06_shap_direccion_variables.png",
        "07_roc_curve_supervivencia_holdout.png",
        "06_distribucion_prob_supervivencia.png",
        "07_calibracion_supervivencia.png",
        "08_deciles_riesgo_falla.png",
        "04_threshold_tradeoff_holdout.png",
    ]:
        path = os.path.join(plots_dir, filename)
        if os.path.exists(path):
            os.remove(path)


def generar_graficos_evaluacion(resultado: dict, config: ConfigManager) -> dict[str, str]:
    plots_dir = _plots_dir(config)
    eliminar_graficos_obsoletos(plots_dir)
    predicciones = resultado["predicciones"]
    member_prob_failure = resultado.get("holdout_member_prob_failure")
    paths = {
        "roc": plot_roc(predicciones, config, plots_dir, member_prob_failure=member_prob_failure),
        "roc_survival": plot_roc_survival(predicciones, config, plots_dir),
        "pr": plot_pr(predicciones, config, plots_dir, member_prob_failure=member_prob_failure),
        "confusion": plot_confusion(predicciones, config, plots_dir),
        "tradeoff": plot_tradeoff(resultado["tradeoff"], resultado["umbral"], plots_dir),
        "topn_tradeoff": plot_topn_tradeoff(predicciones, config, plots_dir),
        "importancia": plot_importancia(resultado["importancia"], plots_dir),
        "shap_direccion": plot_shap_direction(resultado["shap_resumen"], plots_dir),
    }
    logger.info("Graficos guardados en %s", plots_dir)
    return paths
