import logging, optuna, os, json, pickle, time
import pandas as pd
import numpy as np
from datetime import datetime
from src.config import ConfigManager
import lightgbm as lgb

logger = logging.getLogger(__name__)

def obtener_columnas_features(df: pd.DataFrame, config: ConfigManager) -> list[str]:
    columnas_excluidas = {
        config.ID_VARIABLE,
        config.TARGET_VARIABLE,
        config.TARGET_MODEL_VARIABLE,
    }
    return [col for col in df.columns if col not in columnas_excluidas]


def objective(trial: optuna.trial.Trial, df: pd.DataFrame, config: ConfigManager):
    start_time = time.perf_counter()
    if trial.number < config.STARTUP_TRIALS:
        logger.info(f"Trial {trial.number}: Warmup (Exploracion Aleatoria) [{trial.number + 1}/{config.STARTUP_TRIALS}]")
    

    params = config.LGBM_FIXED_PARAMS.copy()

    params.update(
        {
            "learning_rate": trial.suggest_float(
                "learning_rate",
                config.LGBM_TUNING_RANGES["learning_rate"][0],
                config.LGBM_TUNING_RANGES["learning_rate"][1],
                log=True,  # Log=True es ideal para learning_rate porque explora mejor órdenes de magnitud (0.001, 0.01, 0.1)
            ),
            "feature_fraction": trial.suggest_float(
                "feature_fraction",
                config.LGBM_TUNING_RANGES["feature_fraction"][0],
                config.LGBM_TUNING_RANGES["feature_fraction"][1],
            ),
            "num_leaves": trial.suggest_int(
                "num_leaves",
                config.LGBM_TUNING_RANGES["num_leaves"][0],
                config.LGBM_TUNING_RANGES["num_leaves"][1],
            ),
            "min_data_in_leaf": trial.suggest_int(
                "min_data_in_leaf",
                config.LGBM_TUNING_RANGES["min_data_in_leaf"][0],
                config.LGBM_TUNING_RANGES["min_data_in_leaf"][1],
            ),
            "num_iterations": trial.suggest_int(
                "num_iterations",
                config.LGBM_TUNING_RANGES["num_iterations"][0],
                config.LGBM_TUNING_RANGES["num_iterations"][1],
            ),
            # "reg_alpha": trial.suggest_float(
            #     "reg_alpha",
            #     config.LGBM_TUNING_RANGES["reg_alpha"][0],
            #     config.LGBM_TUNING_RANGES["reg_alpha"][1],
            # ),
            # "reg_lambda": trial.suggest_float(
            #     "reg_lambda",
            #     config.LGBM_TUNING_RANGES["reg_lambda"][0],
            #     config.LGBM_TUNING_RANGES["reg_lambda"][1],
            # ),
        }
    )

    X = df[obtener_columnas_features(df, config)]
    y = df[config.TARGET_MODEL_VARIABLE].values
    dataset = lgb.Dataset(X, label=y)

    callbacks = [
        lgb.early_stopping(stopping_rounds=200, verbose=False),
        lgb.log_evaluation(period=0),
    ]

    cv_results = lgb.cv(
        params,
        dataset,
        nfold=config.N_FOLDS,
        stratified=True,
        shuffle=True,
        seed=config.SEED,
        callbacks=callbacks,
    )

    metric_candidates = [k for k in cv_results.keys() if k.endswith("-mean")]
    if metric_candidates:
        logger.debug(
            "Trial %s: métricas devueltas por lgb.cv: %s",
            trial.number,
            metric_candidates,
        )

    if not metric_candidates:
        logger.warning(
            "Trial %s: lgb.cv no devolvió métricas con sufijo '-mean'. Keys obtenidas: %s",
            trial.number,
            list(cv_results.keys()),
        )
        average_precision_best = 0.0
        best_iteration = 0
    else:
        metric_name = metric_candidates[0]
        average_precision_mean = np.array(cv_results[metric_name])
        best_iteration = int(np.argmax(average_precision_mean)) + 1
        average_precision_best = float(average_precision_mean[best_iteration - 1])

    guardar_iteracion(trial, average_precision_best, config, params_completos=params)

    logger.info(f"Trial {trial.number}: | Average Precision (promedio 5-fold) = {average_precision_best:,.4f} | best_iteration = {best_iteration}")
    logger.info(f"Tiempo de ejecución del trial: {time.perf_counter() - start_time:.2f} segundos.")

    return average_precision_best

def guardar_iteracion(trial, metrica, config: ConfigManager, params_completos=None, archivo_base=None):
    if archivo_base is None:
        archivo_base = config.STUDY_NAME

    # Nombre del archivo único para todas las iteraciones
    archivo = f"{config.RESULTS_PATH}/{archivo_base}_iteraciones.json"
    os.makedirs(os.path.dirname(archivo), exist_ok=True)

    # Si se proporcionan params_completos, usarlos; sino, usar solo trial.params
    if params_completos is not None:
        # Combinar parámetros optimizados con fijos
        params_a_guardar = params_completos.copy()
    else:
        params_a_guardar = trial.params

     # Datos de esta iteración
    iteracion_data = {
        "trial_number": trial.number,
        "params": params_a_guardar,
        "value": float(metrica),
        "datetime": datetime.now().isoformat(),
            "state": "COMPLETE",  # Si llegamos aqui, el trial se completo exitosamente
    }

    # Cargar datos existentes si el archivo ya existe
    if os.path.exists(archivo):
        with open(archivo, "r") as f:
            try:
                datos_existentes = json.load(f)
                if not isinstance(datos_existentes, list):
                    datos_existentes = []
            except json.JSONDecodeError:
                datos_existentes = []
    else:
        datos_existentes = []

    # Agregar nueva iteración
    datos_existentes.append(iteracion_data)

    # Guardar todas las iteraciones en el archivo
    with open(archivo, "w") as f:
        json.dump(datos_existentes, f, indent=2)

    logger.info(f"Iteración {trial.number} guardada en {archivo}")
    logger.info(f"Average Precision: {metrica:,.4f} | Parámetros: {trial.params}")


def crear_o_cargar_estudio(study_name: str | None, semilla: int | None, config: ConfigManager) -> optuna.Study:
    study_name = study_name
    
    # Crear carpeta para bases de datos si no existe
    path_db = os.path.join(config.OPTUNA_PATH)
    os.makedirs(path_db, exist_ok=True)

    # Ruta completa de la base de datos
    db_file = os.path.join(path_db, f"{study_name}.db")
    storage = f"sqlite:///{db_file}"
    sampler_file = os.path.join(path_db, f"{study_name}_sampler.pkl")

    # Intentar cargar el sampler previo
    if os.path.exists(sampler_file):
        with open(sampler_file, "rb") as f:
            sampler = pickle.load(f)
        logger.info("Sampler restaurado desde archivo para mantener reproducibilidad.")
    else:
        sampler = optuna.samplers.TPESampler(
                        n_startup_trials=config.STARTUP_TRIALS,
                        seed=semilla
                    )

    # Verificar si existe un estudio previo
    if os.path.exists(db_file):
        logger.info(f"Base de datos encontrada: {db_file}")
        logger.info(f"Cargando estudio existente: {study_name}")

        try:
            study = optuna.load_study(study_name=study_name, storage=storage, sampler=sampler)
            n_trials_previos = len(study.trials)

            logger.info("Estudio cargado exitosamente")
            logger.info(f"Trials previos: {n_trials_previos}")

            if n_trials_previos > 0:
                logger.info(f"Mejor average precision hasta ahora: {study.best_value:,.4f}")

            return study

        except Exception as e:
            logger.warning(f"⚠️ No se pudo cargar el estudio: {e}")
            logger.info("Creando nuevo estudio...")
    else:
        logger.info("No se encontro base de datos previa")
        logger.info(f"Creando nueva base de datos: {db_file}")

    # Crear nuevo estudio
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        sampler=sampler,
        load_if_exists=True,
    )

    logger.info(f"Nuevo estudio creado: {study_name}")
    logger.info(f"Storage: {storage}")

    return study


def optimizador(df: pd.DataFrame, config: ConfigManager, n_trials: int = 30) -> optuna.Study:
    study_name = config.STUDY_NAME

    logger.info(f"Iniciando optimización con CV y {n_trials} trials.")

    # Creo estudio
    study = crear_o_cargar_estudio(study_name=study_name, semilla=config.SEED, config=config)

    # Calcular cuántos trials faltan
    trials_previos = len(study.trials)
    trials_a_ejecutar = max(0, n_trials - trials_previos)

    if trials_previos > 0:
        logger.info(f"Retomando desde trial {trials_previos}")
        logger.info(
            f"Trials a ejecutar: {trials_a_ejecutar} (total objetivo: {n_trials})"
        )
    else:
        logger.info(f"Nueva optimizacion: {n_trials} trials")

    sampler_file = os.path.join(config.OPTUNA_PATH, f"{study_name}_sampler.pkl")

    def save_sampler_callback(study, trial):
        with open(sampler_file, "wb") as f:
            pickle.dump(study.sampler, f)

    # Ejecutar optimización
    if trials_a_ejecutar > 0:
        study.optimize(
            lambda trial: objective(trial, df, config),
            n_trials=trials_a_ejecutar,
            callbacks=[save_sampler_callback]
        )
        logger.info(f"Mejor average precision: {study.best_value:,.4f}")
        logger.info(f"Mejores parámetros: {study.best_params}")
    else:
        logger.info(f"Ya se completaron {n_trials} trials")

    return study
