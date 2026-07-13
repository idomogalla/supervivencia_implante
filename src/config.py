import yaml
import os
import logging

logger = logging.getLogger(__name__)

class ConfigManager:
    _instance = None

    def __new__(cls, path_string: str = "config.yaml"):
        if cls._instance is None:
            logger.info(f"Cargando configuración desde el disco por primera vez: {path_string}")
            cls._instance = super(ConfigManager, cls).__new__(cls)
            cls._instance._load_config(path_string)
        return cls._instance

    def _load_config(self, path_string: str):
        if not os.path.exists(path_string):
            logger.error(f"El archivo de configuración no existe en: {path_string}")
            raise FileNotFoundError(f"No se encontró {path_string}")

        try:
            with open(path_string, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}

            self.STUDY_NAME = cfg.get("STUDY_NAME")

            dataset_cfg = cfg.get("dataset", {})

            def config_value(key: str, default=None):
                return dataset_cfg.get(key, cfg.get(key, default))

            self.DATA_PATH = config_value("DATA_PATH")
            self.ID_VARIABLE = config_value("ID_VARIABLE")
            self.TARGET_VARIABLE = config_value("TARGET_VARIABLE")
            self.TARGET_MODEL_VARIABLE = config_value("TARGET_MODEL_VARIABLE")
            self.TARGET_POSITIVE_CLASS = config_value("TARGET_POSITIVE_CLASS")

            self.SEED = cfg.get("training", {}).get("SEED", 32)
            self.OPTUNA_PATH = cfg.get("training", {}).get("OPTUNA_PATH", "./optuna")
            self.RESULTS_PATH = cfg.get("training", {}).get("RESULTS_PATH", "./resultados")
            self.STARTUP_TRIALS = cfg.get("training", {}).get("STARTUP_TRIALS", 10)
            self.N_FOLDS = cfg.get("training", {}).get("N_FOLDS", 5)

            evaluation_cfg = cfg.get("evaluation", {})
            manual_threshold = evaluation_cfg.get(
                "LGBM_MANUAL_THRESHOLD",
                cfg.get("LGBM_MANUAL_THRESHOLD", None),
            )
            if manual_threshold is None:
                self.LGBM_MANUAL_THRESHOLD = None
            else:
                try:
                    self.LGBM_MANUAL_THRESHOLD = float(manual_threshold)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "LGBM_MANUAL_THRESHOLD debe ser null o un numero entre 0.0 y 1.0, "
                        f"pero se recibio {manual_threshold!r}."
                    ) from exc
                if not 0.0 <= self.LGBM_MANUAL_THRESHOLD <= 1.0:
                    raise ValueError(
                        "LGBM_MANUAL_THRESHOLD debe estar entre 0.0 y 1.0, "
                        f"pero se recibio {self.LGBM_MANUAL_THRESHOLD}."
                    )

            self.TOPN_REFERENCE_N = int(evaluation_cfg.get("TOPN_REFERENCE_N", cfg.get("TOPN_REFERENCE_N", 700)))
            self.TOPN_STEP = int(evaluation_cfg.get("TOPN_STEP", cfg.get("TOPN_STEP", 50)))

            # Accedemos a la sección 'lgbm' de forma segura
            lgbm_cfg = cfg.get("lgbm", {})

            self.LGBM_N_TRIALS = lgbm_cfg.get("n_trial", 30)
            self.STARTUP_TRIALS = lgbm_cfg.get("n_startup_trials", 10)
            ensemble_size_raw = lgbm_cfg.get("ensemble_size", 1)
            try:
                if isinstance(ensemble_size_raw, bool):
                    raise TypeError
                ensemble_size = int(ensemble_size_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "lgbm.ensemble_size debe ser un entero >= 1, "
                    f"pero se recibio {ensemble_size_raw!r}."
                ) from exc
            if isinstance(ensemble_size_raw, float) and not ensemble_size_raw.is_integer():
                raise ValueError(
                    "lgbm.ensemble_size debe ser un entero >= 1, "
                    f"pero se recibio {ensemble_size_raw!r}."
                )
            if ensemble_size < 1:
                raise ValueError(
                    "lgbm.ensemble_size debe ser un entero >= 1, "
                    f"pero se recibio {ensemble_size}."
                )
            self.LGBM_ENSEMBLE_SIZE = ensemble_size

            # Parámetros Fijos de LightGBM
            # Guardamos esto en un diccionario para pasarlo directo a lgb.train / lgb.cv
            self.LGBM_FIXED_PARAMS = {
                "objective": lgbm_cfg.get("objective", "binary"),
                "boosting": lgbm_cfg.get("boosting", "gbdt"),
                "metric": lgbm_cfg.get("metric", "average_precision"),
                "first_metric_only": lgbm_cfg.get("first_metric_only", False),
                "max_depth": lgbm_cfg.get("max_depth", -1),
                "max_bin": lgbm_cfg.get("max_bin", 31),
                "min_gain_to_split": lgbm_cfg.get("min_gain_to_split", 0.0),
                "verbosity": lgbm_cfg.get("verbosity", -1),
                "boost_from_average": lgbm_cfg.get("boost_from_average", True),
                "force_row_wise": lgbm_cfg.get("force_row_wise", True),
                "feature_pre_filter": lgbm_cfg.get("feature_pre_filter", False),
                "extra_trees": lgbm_cfg.get("extra_trees", False),
                "is_unbalance": lgbm_cfg.get("is_unbalance", False)
            }

            # Rangos de Optimización para Optuna
            # Guardamos los límites (listas de [min, max]) con valores por defecto seguros por si no están en el YAML
            self.LGBM_TUNING_RANGES = {
                "learning_rate": lgbm_cfg.get("learning_rate", [0.001, 0.5]),
                "feature_fraction": lgbm_cfg.get("feature_fraction", [0.1, 1.0]),
                "num_leaves": lgbm_cfg.get("num_leaves", [5, 200]),
                "min_data_in_leaf": lgbm_cfg.get("min_data_in_leaf", [1, 500]),
                "num_iterations": lgbm_cfg.get("num_iterations", [100, 3000]),
                # "reg_alpha": lgbm_cfg.get("reg_alpha", [100, 3000]),
                # "reg_lambda": lgbm_cfg.get("reg_lambda", [100, 3000])
            }

            required_fields = [
                "STUDY_NAME",
                "DATA_PATH",
                "ID_VARIABLE",
                "TARGET_VARIABLE",
                "TARGET_MODEL_VARIABLE",
                "TARGET_POSITIVE_CLASS",
            ]
            for field in required_fields:
                if getattr(self, field) is None:
                    raise ValueError(f"Falta la variable obligatoria en el config: '{field}'")

            if self.TARGET_VARIABLE == self.TARGET_MODEL_VARIABLE:
                raise ValueError(
                    "TARGET_VARIABLE y TARGET_MODEL_VARIABLE deben ser columnas distintas."
                )

            if self.TARGET_POSITIVE_CLASS != "failure":
                raise ValueError("TARGET_POSITIVE_CLASS debe ser 'failure' para este flujo.")

            logger.info("Configuración cargada y validada correctamente en el Singleton.")

        except Exception as e:
            logger.critical(f"Error fatal al cargar el archivo de configuración: {e}", exc_info=True)
            # Si falla la primera vez, nos aseguramos de resetear la instancia 
            # para que permita reintentarlo en la próxima llamada si fuera necesario
            ConfigManager._instance = None
            raise
