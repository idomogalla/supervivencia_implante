import logging
import pandas as pd

logger = logging.getLogger(__name__)

def carga_dataset(path: str) -> pd.DataFrame | None:
    logger.info(f"Cargando el dataset desde {path}.")
    try: 
        df = pd.read_csv(path)
        logger.info(f"Dataset cargado con {df.shape[0]} filas y {df.shape[1]} columnas.")
        return df
    except Exception as e:
        logger.error(f"Error al cargar el dataset: {e}", exc_info=True)
        return None