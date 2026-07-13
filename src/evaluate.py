import logging
import os
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.config import ConfigManager
from src.optimization import obtener_columnas_features

logger = logging.getLogger(__name__)


def _ensure_dirs(config: ConfigManager) -> dict[str, str]:
    paths = {
        "modelos": os.path.join(config.RESULTS_PATH, "modelos"),
        "predicciones": os.path.join(config.RESULTS_PATH, "predicciones"),
        "metricas": os.path.join(config.RESULTS_PATH, "metricas"),
    }
    for path in paths.values():
        os.makedirs(path, exist_ok=True)
    return paths


def _safe_metric(metric_fn, y_true, y_score) -> float:
    try:
        return float(metric_fn(y_true, y_score))
    except ValueError:
        return float("nan")


def _preparar_params(mejores_params: dict[str, Any]) -> tuple[dict[str, Any], int]:
    params = mejores_params.copy()
    num_iterations = int(
        params.pop(
            "num_iterations",
            params.pop("num_boost_round", params.pop("n_estimators", 100)),
        )
    )
    return params, num_iterations


def _generar_primos(inicio: int = 100000, fin: int = 1000000) -> list[int]:
    if inicio > fin:
        raise ValueError("El rango de primos es invalido.")

    criba = np.ones(fin + 1, dtype=bool)
    criba[:2] = False
    limite = int(np.sqrt(fin)) + 1
    for numero in range(2, limite):
        if criba[numero]:
            criba[numero * numero : fin + 1 : numero] = False
    return [int(numero) for numero in np.nonzero(criba[inicio : fin + 1])[0] + inicio]


def generar_semillas_ensamble(base_seed: int, ensemble_size: int) -> list[int]:
    if ensemble_size < 1:
        raise ValueError("ensemble_size debe ser >= 1.")
    if ensemble_size == 1:
        return [int(base_seed)]

    primos = _generar_primos()
    if ensemble_size > len(primos):
        raise ValueError(
            "ensemble_size excede la cantidad de semillas primas disponibles "
            "entre 100000 y 1000000."
        )

    rng = np.random.default_rng(int(base_seed))
    indices = rng.choice(len(primos), size=ensemble_size, replace=False)
    return [primos[int(indice)] for indice in indices]


def _params_con_semilla(params: dict[str, Any], seed: int) -> dict[str, Any]:
    params_seed = params.copy()
    for key in [
        "seed",
        "feature_fraction_seed",
        "bagging_seed",
        "data_random_seed",
        "drop_seed",
    ]:
        params_seed[key] = int(seed)
    return params_seed


def _normalizar_modelos(modelos: lgb.Booster | list[lgb.Booster]) -> list[lgb.Booster]:
    if isinstance(modelos, list):
        return modelos
    return [modelos]


def entrenar_modelo_final(
    df_train: pd.DataFrame,
    mejores_params: dict[str, Any],
    config: ConfigManager,
    seed: int | None = None,
) -> tuple[lgb.Booster, list[str]]:
    params, num_iterations = _preparar_params(mejores_params)
    if seed is not None:
        params = _params_con_semilla(params, seed)
    feature_cols = obtener_columnas_features(df_train, config)

    dataset = lgb.Dataset(
        df_train[feature_cols],
        label=df_train[config.TARGET_MODEL_VARIABLE].values,
    )

    logger.info(
        "Entrenando modelo final con %s features y %s iteraciones.",
        len(feature_cols),
        num_iterations,
    )
    modelo = lgb.train(
        params=params,
        train_set=dataset,
        num_boost_round=num_iterations,
    )

    return modelo, feature_cols


def entrenar_modelos_finales(
    df_train: pd.DataFrame,
    mejores_params: dict[str, Any],
    config: ConfigManager,
) -> tuple[list[lgb.Booster], list[str], list[int]]:
    semillas = generar_semillas_ensamble(config.SEED, config.LGBM_ENSEMBLE_SIZE)
    modelos: list[lgb.Booster] = []
    feature_cols: list[str] | None = None

    logger.info(
        "Entrenando ensamble LightGBM con %s modelo(s). Semillas: %s",
        len(semillas),
        semillas,
    )
    for idx, seed in enumerate(semillas, start=1):
        logger.info("Entrenando miembro %s/%s con seed=%s.", idx, len(semillas), seed)
        modelo, cols = entrenar_modelo_final(df_train, mejores_params, config, seed=seed)
        modelos.append(modelo)
        if feature_cols is None:
            feature_cols = cols
        elif cols != feature_cols:
            raise ValueError("Las columnas de features cambiaron entre miembros del ensamble.")

    if feature_cols is None:
        raise ValueError("No se entreno ningun modelo LightGBM.")
    return modelos, feature_cols, semillas


def predecir_prob_failure_por_modelo(
    modelos: lgb.Booster | list[lgb.Booster],
    df: pd.DataFrame,
    feature_cols: list[str],
) -> np.ndarray:
    modelos_list = _normalizar_modelos(modelos)
    predicciones = [
        np.asarray(modelo.predict(df[feature_cols]), dtype=float)
        for modelo in modelos_list
    ]
    return np.vstack(predicciones)


def predecir_prob_failure_ensamble(
    modelos: lgb.Booster | list[lgb.Booster],
    df: pd.DataFrame,
    feature_cols: list[str],
) -> np.ndarray:
    return predecir_prob_failure_por_modelo(modelos, df, feature_cols).mean(axis=0)


def crear_predicciones(
    modelo: lgb.Booster | list[lgb.Booster],
    df_valid: pd.DataFrame,
    feature_cols: list[str],
    config: ConfigManager,
    umbral: float,
) -> pd.DataFrame:
    prob_failure = predecir_prob_failure_ensamble(modelo, df_valid, feature_cols)
    prob_survival = 1.0 - prob_failure
    predicted_failure = (prob_failure >= umbral).astype(int)

    predicciones = pd.DataFrame(
        {
            config.ID_VARIABLE: df_valid[config.ID_VARIABLE].values,
            config.TARGET_VARIABLE: df_valid[config.TARGET_VARIABLE].values,
            config.TARGET_MODEL_VARIABLE: df_valid[config.TARGET_MODEL_VARIABLE].values,
            "prob_failure_10y": prob_failure,
            "prob_survival_10y": prob_survival,
            "predicted_failure": predicted_failure,
            "predicted_survival": 1 - predicted_failure,
        },
        index=df_valid.index,
    )
    return predicciones


def agregar_predicciones_umbral(predicciones: pd.DataFrame, umbral: float) -> pd.DataFrame:
    pred = predicciones.copy()
    pred["predicted_failure"] = (pred["prob_failure_10y"] >= umbral).astype(int)
    pred["predicted_survival"] = 1 - pred["predicted_failure"]
    return pred


def crear_predicciones_oof_lightgbm(
    df_train_dev: pd.DataFrame,
    mejores_params: dict[str, Any],
    config: ConfigManager,
) -> tuple[pd.DataFrame, list[str]]:
    params, num_iterations = _preparar_params(mejores_params)
    semillas = generar_semillas_ensamble(config.SEED, config.LGBM_ENSEMBLE_SIZE)
    feature_cols = obtener_columnas_features(df_train_dev, config)
    y = df_train_dev[config.TARGET_MODEL_VARIABLE].astype(int).to_numpy()
    prob_failure = np.zeros(len(df_train_dev), dtype=float)

    cv = StratifiedKFold(
        n_splits=config.N_FOLDS,
        shuffle=True,
        random_state=config.SEED,
    )

    logger.info(
        "Generando predicciones OOF sobre train_dev con %s folds y %s modelo(s) por fold para seleccionar umbral.",
        config.N_FOLDS,
        len(semillas),
    )
    for fold, (train_idx, valid_idx) in enumerate(cv.split(df_train_dev[feature_cols], y), start=1):
        fold_train = df_train_dev.iloc[train_idx]
        fold_valid = df_train_dev.iloc[valid_idx]
        prob_fold = np.zeros(len(fold_valid), dtype=float)
        for member_idx, seed in enumerate(semillas, start=1):
            dataset = lgb.Dataset(
                fold_train[feature_cols],
                label=fold_train[config.TARGET_MODEL_VARIABLE].values,
            )
            modelo_fold = lgb.train(
                params=_params_con_semilla(params, seed),
                train_set=dataset,
                num_boost_round=num_iterations,
            )
            prob_fold += np.asarray(modelo_fold.predict(fold_valid[feature_cols]), dtype=float)
            logger.info(
                "Fold OOF %s/%s, miembro %s/%s completado.",
                fold,
                config.N_FOLDS,
                member_idx,
                len(semillas),
            )
        prob_failure[valid_idx] = prob_fold / len(semillas)
        logger.info("Fold OOF %s/%s completado.", fold, config.N_FOLDS)

    predicciones_oof = pd.DataFrame(
        {
            config.ID_VARIABLE: df_train_dev[config.ID_VARIABLE].values,
            config.TARGET_VARIABLE: df_train_dev[config.TARGET_VARIABLE].values,
            config.TARGET_MODEL_VARIABLE: y,
            "prob_failure_10y": prob_failure,
            "prob_survival_10y": 1.0 - prob_failure,
        },
        index=df_train_dev.index,
    )
    return predicciones_oof, feature_cols


def construir_tradeoff_umbral(y_true: np.ndarray, prob_failure: np.ndarray) -> pd.DataFrame:
    thresholds = np.unique(np.concatenate(([0.0, 0.5, 1.0], prob_failure)))
    rows = []

    for threshold in thresholds:
        y_pred = (prob_failure >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        rows.append(
            {
                "threshold": float(threshold),
                "precision_failure": float(precision),
                "recall_failure": float(recall),
                "f1_failure": float(f1),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "tp": int(tp),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
            }
        )

    return pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)


def seleccionar_umbral(tradeoff: pd.DataFrame) -> float:
    # Para otro criterio: reemplazar f1_failure por F2, filtrar recall minimo,
    # o devolver un umbral fijo como 0.5.
    seleccionado = tradeoff.sort_values(
        ["f1_failure", "recall_failure", "precision_failure", "threshold"],
        ascending=[False, False, False, True],
    ).iloc[0]
    return float(seleccionado["threshold"])


def calcular_metricas(
    predicciones: pd.DataFrame,
    config: ConfigManager,
    split: str = "holdout",
    threshold_failure: float | None = None,
    threshold_source: str | None = None,
    threshold_criterion: str | None = None,
) -> pd.DataFrame:
    y_failure = predicciones[config.TARGET_MODEL_VARIABLE].astype(int).to_numpy()
    prob_failure = predicciones["prob_failure_10y"].to_numpy()
    y_pred_failure = predicciones["predicted_failure"].astype(int).to_numpy()

    y_survival = predicciones[config.TARGET_VARIABLE].astype(int).to_numpy()
    prob_survival = predicciones["prob_survival_10y"].to_numpy()
    y_pred_survival = predicciones["predicted_survival"].astype(int).to_numpy()

    tn, fp, fn, tp = confusion_matrix(y_failure, y_pred_failure, labels=[0, 1]).ravel()
    row = {
        "split": split,
        "target_model": config.TARGET_MODEL_VARIABLE,
        "positive_class": config.TARGET_POSITIVE_CLASS,
        "threshold_failure": float(threshold_failure) if threshold_failure is not None else float("nan"),
        "threshold_source": threshold_source,
        "threshold_criterion": threshold_criterion,
        "roc_auc_failure": _safe_metric(roc_auc_score, y_failure, prob_failure),
        "pr_auc_failure": _safe_metric(average_precision_score, y_failure, prob_failure),
        "accuracy": float(accuracy_score(y_failure, y_pred_failure)),
        "precision_failure": float(precision_score(y_failure, y_pred_failure, zero_division=0)),
        "recall_failure": float(recall_score(y_failure, y_pred_failure, zero_division=0)),
        "f1_failure": float(f1_score(y_failure, y_pred_failure, zero_division=0)),
        "roc_auc_survival": _safe_metric(roc_auc_score, y_survival, prob_survival),
        "pr_auc_survival": _safe_metric(average_precision_score, y_survival, prob_survival),
        "precision_survival": float(precision_score(y_survival, y_pred_survival, zero_division=0)),
        "recall_survival": float(recall_score(y_survival, y_pred_survival, zero_division=0)),
        "f1_survival": float(f1_score(y_survival, y_pred_survival, zero_division=0)),
        "brier_survival": float(brier_score_loss(y_survival, prob_survival)),
        "logloss_survival": _safe_metric(log_loss, y_survival, prob_survival),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }
    return pd.DataFrame([row])


def calcular_matriz_confusion(predicciones: pd.DataFrame, config: ConfigManager, split: str) -> pd.DataFrame:
    y_true = predicciones[config.TARGET_MODEL_VARIABLE].astype(int).to_numpy()
    y_pred = predicciones["predicted_failure"].astype(int).to_numpy()
    matriz = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(
        matriz,
        index=pd.Index(["actual_survival", "actual_failure"], name="actual"),
        columns=pd.Index(["predicted_survival", "predicted_failure"], name="predicted"),
    ).reset_index().assign(split=split)


def calcular_importancia(modelo: lgb.Booster | list[lgb.Booster]) -> pd.DataFrame:
    modelos = _normalizar_modelos(modelo)
    rows = []
    for miembro in modelos:
        rows.append(
            pd.DataFrame(
                {
                    "feature": miembro.feature_name(),
                    "gain": miembro.feature_importance(importance_type="gain"),
                    "split": miembro.feature_importance(importance_type="split"),
                }
            )
        )

    importancia = pd.concat(rows, ignore_index=True)
    return (
        importancia.groupby("feature", as_index=False)
        .agg(gain=("gain", "mean"), split=("split", "mean"))
        .sort_values(["gain", "split"], ascending=False)
    )


def calcular_shap_direccion(
    modelo: lgb.Booster | list[lgb.Booster],
    df_valid: pd.DataFrame,
    feature_cols: list[str],
    config: ConfigManager,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    contribuciones_modelos = []
    for miembro in _normalizar_modelos(modelo):
        contribuciones = np.asarray(
            miembro.predict(df_valid[feature_cols], pred_contrib=True),
            dtype=float,
        )
        if contribuciones.ndim != 2 or contribuciones.shape[1] < len(feature_cols):
            raise ValueError(
                "LightGBM devolvio contribuciones SHAP con una forma inesperada: "
                f"{contribuciones.shape}."
            )
        contribuciones_modelos.append(contribuciones[:, : len(feature_cols)])

    shap_failure = np.mean(np.stack(contribuciones_modelos, axis=0), axis=0)
    shap_df = pd.DataFrame(shap_failure, columns=feature_cols, index=df_valid.index)

    resumen = pd.DataFrame(
        {
            "feature": feature_cols,
            "mean_abs_shap_failure": np.abs(shap_failure).mean(axis=0),
            "mean_shap_failure": shap_failure.mean(axis=0),
        }
    )
    resumen["mean_shap_survival"] = -resumen["mean_shap_failure"]
    resumen["direction"] = np.select(
        [
            resumen["mean_shap_failure"] > 0,
            resumen["mean_shap_failure"] < 0,
        ],
        [
            "empuja hacia falla",
            "empuja hacia supervivencia",
        ],
        default="neutral",
    )
    resumen = resumen.sort_values(
        ["mean_abs_shap_failure", "feature"],
        ascending=[False, True],
    ).reset_index(drop=True)

    contribuciones_wide = shap_df.reset_index(drop=True)
    contribuciones_wide.insert(0, config.ID_VARIABLE, df_valid[config.ID_VARIABLE].to_numpy())
    contribuciones_long = contribuciones_wide.melt(
        id_vars=config.ID_VARIABLE,
        var_name="feature",
        value_name="shap_failure",
    )
    contribuciones_long["shap_survival"] = -contribuciones_long["shap_failure"]

    return resumen, contribuciones_long


def calcular_deciles(predicciones: pd.DataFrame, config: ConfigManager) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred = predicciones.copy()
    pred["decile_prob_survival"] = pd.qcut(
        pred["prob_survival_10y"].rank(method="first"),
        q=10,
        labels=False,
    ) + 1
    calibracion = (
        pred.groupby("decile_prob_survival", as_index=False)
        .agg(
            n=(config.ID_VARIABLE, "size"),
            mean_prob_survival=("prob_survival_10y", "mean"),
            observed_survival_rate=(config.TARGET_VARIABLE, "mean"),
            mean_prob_failure=("prob_failure_10y", "mean"),
            observed_failure_rate=(config.TARGET_MODEL_VARIABLE, "mean"),
        )
    )

    pred["decile_riesgo_falla"] = pd.qcut(
        pred["prob_failure_10y"].rank(method="first"),
        q=10,
        labels=False,
    ) + 1
    riesgo = (
        pred.groupby("decile_riesgo_falla", as_index=False)
        .agg(
            n=(config.ID_VARIABLE, "size"),
            mean_prob_failure=("prob_failure_10y", "mean"),
            observed_failure_rate=(config.TARGET_MODEL_VARIABLE, "mean"),
            mean_prob_survival=("prob_survival_10y", "mean"),
            observed_survival_rate=(config.TARGET_VARIABLE, "mean"),
        )
    )
    return calibracion, riesgo


def guardar_modelos_lightgbm(
    modelos: list[lgb.Booster],
    semillas: list[int],
    modelos_dir: str,
) -> tuple[str, dict[str, Any]]:
    if len(modelos) != len(semillas):
        raise ValueError("La cantidad de modelos y semillas no coincide.")

    if len(modelos) == 1:
        modelo_path = os.path.join(modelos_dir, "lightgbm_booster.txt")
        modelos[0].save_model(modelo_path)
        return modelo_path, {
            "modelo": modelo_path,
            "ensemble_size": 1,
            "ensemble_seeds": semillas,
        }

    miembros = []
    for modelo, seed in zip(modelos, semillas):
        modelo_path = os.path.join(modelos_dir, f"lightgbm_booster_seed_{seed}.txt")
        modelo.save_model(modelo_path)
        miembros.append({"seed": int(seed), "path": modelo_path})

    manifest_path = os.path.join(modelos_dir, "lightgbm_ensemble.yml")
    with open(manifest_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "ensemble_size": len(modelos),
                "seeds": [int(seed) for seed in semillas],
                "models": miembros,
            },
            f,
            sort_keys=False,
        )

    return manifest_path, {
        "modelo": manifest_path,
        "modelos": [miembro["path"] for miembro in miembros],
        "ensemble_size": len(modelos),
        "ensemble_seeds": semillas,
    }


def entrenar_y_evaluar_lightgbm(
    df_train: pd.DataFrame,
    df_valid: pd.DataFrame,
    mejores_params: dict[str, Any],
    config: ConfigManager,
    split_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    paths = _ensure_dirs(config)

    pred_oof_base, _ = crear_predicciones_oof_lightgbm(df_train, mejores_params, config)
    tradeoff = construir_tradeoff_umbral(
        pred_oof_base[config.TARGET_MODEL_VARIABLE].astype(int).to_numpy(),
        pred_oof_base["prob_failure_10y"].to_numpy(),
    )
    if config.LGBM_MANUAL_THRESHOLD is None:
        umbral = seleccionar_umbral(tradeoff)
        criterio_umbral = "max_f1_failure_oof_train_dev"
        fuente_umbral = "predicciones_oof_train_dev"
    else:
        umbral = config.LGBM_MANUAL_THRESHOLD
        criterio_umbral = "manual_configured_threshold"
        fuente_umbral = "config.evaluation.LGBM_MANUAL_THRESHOLD"

    predicciones_oof = agregar_predicciones_umbral(pred_oof_base, umbral)

    modelos, feature_cols, semillas_ensamble = entrenar_modelos_finales(df_train, mejores_params, config)
    predicciones = crear_predicciones(modelos, df_valid, feature_cols, config, umbral=umbral)
    holdout_member_prob_failure = predecir_prob_failure_por_modelo(modelos, df_valid, feature_cols)
    metricas = calcular_metricas(
        predicciones,
        config,
        split="holdout",
        threshold_failure=umbral,
        threshold_source=fuente_umbral,
        threshold_criterion=criterio_umbral,
    )
    metricas_oof = calcular_metricas(
        predicciones_oof,
        config,
        split="oof_train_dev",
        threshold_failure=umbral,
        threshold_source=fuente_umbral,
        threshold_criterion=criterio_umbral,
    )
    if split_info:
        for key, value in split_info.items():
            metricas[key] = value
            metricas_oof[key] = value
    matriz_confusion = calcular_matriz_confusion(predicciones, config, split="holdout")
    importancia = calcular_importancia(modelos)
    calibracion, riesgo = calcular_deciles(predicciones, config)
    shap_resumen, shap_contribuciones = calcular_shap_direccion(
        modelos,
        df_valid,
        feature_cols,
        config,
    )

    predicciones_path = os.path.join(paths["predicciones"], "predicciones_holdout.csv")
    predicciones_oof_path = os.path.join(paths["predicciones"], "predicciones_oof_train_dev.csv")
    metricas_path = os.path.join(paths["metricas"], "metricas_holdout.csv")
    metricas_oof_path = os.path.join(paths["metricas"], "metricas_oof_train_dev.csv")
    tradeoff_path = os.path.join(paths["metricas"], "threshold_tradeoff_oof_train_dev.csv")
    matriz_confusion_path = os.path.join(paths["metricas"], "matriz_confusion_holdout.csv")
    importancia_path = os.path.join(paths["metricas"], "importancia_variables.csv")
    calibracion_path = os.path.join(paths["metricas"], "calibracion_deciles_supervivencia.csv")
    riesgo_path = os.path.join(paths["metricas"], "tasa_falla_deciles_riesgo.csv")
    shap_resumen_path = os.path.join(paths["metricas"], "shap_resumen_variables.csv")
    shap_contribuciones_path = os.path.join(paths["metricas"], "shap_contribuciones_holdout.csv")
    umbral_path = os.path.join(paths["metricas"], "umbral_seleccionado.yml")
    obsolete_tradeoff_path = os.path.join(paths["metricas"], "threshold_tradeoff_holdout.csv")
    if os.path.exists(obsolete_tradeoff_path):
        os.remove(obsolete_tradeoff_path)

    modelo_path, artefactos_modelos = guardar_modelos_lightgbm(
        modelos,
        semillas_ensamble,
        paths["modelos"],
    )
    predicciones.to_csv(predicciones_path, index=False)
    predicciones_oof.to_csv(predicciones_oof_path, index=False)
    metricas.to_csv(metricas_path, index=False)
    metricas_oof.to_csv(metricas_oof_path, index=False)
    tradeoff.to_csv(tradeoff_path, index=False)
    matriz_confusion.to_csv(matriz_confusion_path, index=False)
    importancia.to_csv(importancia_path, index=False)
    calibracion.to_csv(calibracion_path, index=False)
    riesgo.to_csv(riesgo_path, index=False)
    shap_resumen.to_csv(shap_resumen_path, index=False)
    shap_contribuciones.to_csv(shap_contribuciones_path, index=False)
    with open(umbral_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "threshold": float(umbral),
                "criterio": criterio_umbral,
                "fuente_umbral": fuente_umbral,
                "uso_holdout": "evaluacion_final_unicamente",
                "target_model": config.TARGET_MODEL_VARIABLE,
                "positive_class": config.TARGET_POSITIVE_CLASS,
                **(split_info or {}),
            },
            f,
            sort_keys=False,
        )

    logger.info("Modelo final guardado en %s", modelo_path)
    logger.info("Metricas holdout guardadas en %s", metricas_path)

    return {
        "modelo": modelos[0] if len(modelos) == 1 else modelos,
        "modelos": modelos,
        "ensemble_seeds": semillas_ensamble,
        "holdout_member_prob_failure": holdout_member_prob_failure,
        "feature_cols": feature_cols,
        "predicciones": predicciones,
        "predicciones_oof": predicciones_oof,
        "metricas": metricas,
        "metricas_oof": metricas_oof,
        "umbral": umbral,
        "tradeoff": tradeoff,
        "matriz_confusion": matriz_confusion,
        "importancia": importancia,
        "calibracion": calibracion,
        "riesgo": riesgo,
        "shap_resumen": shap_resumen,
        "shap_contribuciones": shap_contribuciones,
        "artefactos": {
            **artefactos_modelos,
            "predicciones": predicciones_path,
            "predicciones_oof": predicciones_oof_path,
            "metricas": metricas_path,
            "metricas_oof": metricas_oof_path,
            "tradeoff": tradeoff_path,
            "matriz_confusion": matriz_confusion_path,
            "importancia": importancia_path,
            "calibracion": calibracion_path,
            "riesgo": riesgo_path,
            "shap_resumen": shap_resumen_path,
            "shap_contribuciones": shap_contribuciones_path,
            "umbral": umbral_path,
        },
    }
