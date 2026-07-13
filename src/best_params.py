import json
import logging
from src.config import ConfigManager

logger = logging.getLogger(__name__)

def cargar_mejores_hiperparametros(archivo_base: str, config: ConfigManager) -> dict:
    logger.info("Inicio de carga de los mejores hiperparámetros")
    archivo = f"{config.RESULTS_PATH}/{archivo_base}_iteraciones.json"

    try:
        with open(archivo, 'r') as f:
            iteraciones = json.load(f)
  
        if not iteraciones:
            raise ValueError("No se encontraron iteraciones en el archivo")
  
        # Encontrar la iteración con mayor metrica
        mejor_iteracion = max(iteraciones, key=lambda x: x['value'])
        mejores_params = mejor_iteracion['params']
        mejor_metrica = mejor_iteracion['value']
  
        logger.info(f"Mejores hiperparámetros cargados desde {archivo}")
        logger.info(f"Mejor métrica encontrada: {mejor_metrica:,.0f}")
        logger.info(f"Trial número: {mejor_iteracion['trial_number']}")
        logger.info(f"Parámetros: {mejores_params}")
  
        return mejores_params
  
    except FileNotFoundError:
        logger.error(f"No se encontró el archivo {archivo}")
        logger.error("Asegúrate de haber ejecutado la optimización con Optuna primero")
        raise
    except Exception as e:
        logger.error(f"Error al cargar mejores hiperparámetros: {e}")
        raise
