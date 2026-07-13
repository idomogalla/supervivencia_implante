import os
import datetime
import logging

from src.config import ConfigManager
from src.loader import carga_dataset
from src.preprocess import *
from src.optimization import optimizador
from src.best_params import cargar_mejores_hiperparametros
from src.evaluate import entrenar_y_evaluar_lightgbm
from src.charts import generar_graficos_evaluacion
from src.split import COMMON_RANDOM_STATE, COMMON_TEST_SIZE, ensure_failure_target, split_train_dev_holdout

os.makedirs("./logs", exist_ok=True)

fecha = datetime.datetime.now().strftime("%Y-%m-%d %H-%M-%S")
nombre_log = f"log_{fecha}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - Line %(lineno)d - %(message)s",
    handlers = [
        logging.FileHandler(f"./logs/{nombre_log}", mode="w", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def main():
    logger.info("Inicio de ejecución.")

    config = ConfigManager("./config.yaml")

    df = carga_dataset(config.DATA_PATH)
    if df is None:
        raise RuntimeError("No se pudo cargar el dataset.")

    logger.info("Conversión de las columnas categóricas")
    df = convertir_categoricas(df) # type: ignore

    df = agregar_helpers_riesgo(df) # type: ignore 0
    df = agregar_features_geometricas(df) # type: ignore 1 
    #df = agregar_features_torque(df) # type: ignore 2 
    #df = agregar_features_biologicas_periodontales(df) # type: ignore 3
    #df = agregar_features_oseas_quirurgicas(df) # type: ignore 4
    #df = agregar_features_bruxismo_biomecanica(df) # type: ignore 5
    df = agregar_features_protocolo(df) # type: ignore 6
    #df = agregar_features_paciente(df) # type: ignore 7
    #df = agregar_features_protocolo_agresivo_corregido(df) # type: ignore 8
    #df = agregar_features_torque_minimo(df) # type: ignore B
    #df = agregar_features_biomecanica_compacta(df) #type: ignore C
    #df = agregar_features_triadas_cross_domain(df) # type: ignore D
    #df = agregar_categoricas_combinadas_experimentales(df) # type: ignore E
    #df = agregar_features_protocolo_agresivo_lite(df) # type: ignore F
    #df = agregar_features_biologico_severo_compacto(df) # type: ignore G

    df = ensure_failure_target(
        df,
        survival_col=config.TARGET_VARIABLE,
        failure_col=config.TARGET_MODEL_VARIABLE,
    )

    logger.info("Creando/reutilizando holdout final común estratificado del 20%.")
    df_train, df_valid, holdout_ids_path = split_train_dev_holdout(
        df,
        id_col=config.ID_VARIABLE,
        stratify_col=config.TARGET_MODEL_VARIABLE,
        output_dir=os.path.join(config.RESULTS_PATH, "splits"),
        test_size=COMMON_TEST_SIZE,
        random_state=COMMON_RANDOM_STATE,
    )
    split_info = {
        "split_strategy": "common_stratified_train_dev_holdout",
        "train_dev_n": int(len(df_train)),
        "holdout_n": int(len(df_valid)),
        "holdout_test_size": float(COMMON_TEST_SIZE),
        "holdout_random_state": int(COMMON_RANDOM_STATE),
        "holdout_ids_path": str(holdout_ids_path),
    }

    # Optimización de hiperparámetros
    study = optimizador(df_train, config, n_trials=config.LGBM_N_TRIALS)

    logger.info("Análisis de resultados")
    trials_df = study.trials_dataframe()
    if len(trials_df) > 0 and "value" in trials_df.columns:
        top_5 = trials_df.sort_values("value", ascending=False).head(5)
        logger.info("Top 5 mejores trials:")
        for _, trial in top_5.iterrows():
            logger.info("Trial %s: %.4f", trial["number"], trial["value"])

    mejores_params = cargar_mejores_hiperparametros(config.STUDY_NAME, config)

    resultado = entrenar_y_evaluar_lightgbm(
        df_train,
        df_valid,
        mejores_params,
        config,
        split_info=split_info,
    )
    generar_graficos_evaluacion(resultado, config)

    logger.info("Metricas holdout:")
    logger.info("\n%s", resultado["metricas"].to_string(index=False))

    logger.info("Fin de ejecución.")

if __name__ == "__main__":
    main()
