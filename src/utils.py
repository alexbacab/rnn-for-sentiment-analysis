"""
Módulo de utilidades para el proyecto RNN de análisis de sentimiento.
Contiene funciones auxiliares para logging, procesamiento de métricas y mapeos de clases.
"""

import json
import logging
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


def configurar_logging(nombre_archivo: str = "rnn_sentiment.log") -> logging.Logger:
    """
    Configura el sistema de logging para el proyecto.
    
    Args:
        nombre_archivo: Nombre del archivo de log (default: rnn_sentiment.log)
    
    Returns:
        Logger configurado
    """
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)
    
    # Handler para archivo
    file_handler = logging.FileHandler(nombre_archivo)
    file_handler.setLevel(logging.DEBUG)
    
    # Handler para consola
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Formato
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def mapear_estrellas_a_sentimiento(estrellas: int) -> str:
    """
    Mapea valores de estrellas a etiquetas de sentimiento.
    
    Args:
        estrellas: Número de estrellas (1-5)
    
    Returns:
        Etiqueta de sentimiento: 'negativo', 'neutral' o 'positivo'
    """
    if estrellas <= 2:
        return 'negativo'
    elif estrellas == 3:
        return 'neutral'
    else:  # 4 o 5
        return 'positivo'


def crear_mapeo_clases() -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    Crea mapeos de etiquetas de sentimiento a índices numéricos y viceversa.
    
    Returns:
        Tupla con (mapeo_etiqueta_a_idx, mapeo_idx_a_etiqueta)
    """
    etiquetas = ['negativo', 'neutral', 'positivo']
    mapeo_etiqueta_a_idx = {etiqueta: idx for idx, etiqueta in enumerate(etiquetas)}
    mapeo_idx_a_etiqueta = {idx: etiqueta for idx, etiqueta in enumerate(etiquetas)}
    return mapeo_etiqueta_a_idx, mapeo_idx_a_etiqueta


def guardar_reporte(
    reporte: Dict,
    ruta_salida: str = "training_report.json"
) -> None:
    """
    Guarda un reporte de entrenamiento en formato JSON.
    
    Args:
        reporte: Diccionario con métricas del entrenamiento
        ruta_salida: Ruta donde guardar el reporte
    """
    # Convertir arrays de NumPy a listas para serialización JSON
    reporte_serializable = {}
    for clave, valor in reporte.items():
        if isinstance(valor, np.ndarray):
            reporte_serializable[clave] = valor.tolist()
        elif isinstance(valor, (np.integer, np.floating)):
            reporte_serializable[clave] = float(valor)
        else:
            reporte_serializable[clave] = valor
    
    with open(ruta_salida, 'w') as f:
        json.dump(reporte_serializable, f, indent=4)
    
    print(f"Reporte guardado en: {ruta_salida}")


def cargar_reporte(ruta_entrada: str) -> Dict:
    """
    Carga un reporte de entrenamiento desde un archivo JSON.
    
    Args:
        ruta_entrada: Ruta del archivo de reporte
    
    Returns:
        Diccionario con las métricas cargadas
    """
    with open(ruta_entrada, 'r') as f:
        reporte = json.load(f)
    return reporte


def crear_timestamp() -> str:
    """
    Crea una marca de tiempo formateada.
    
    Returns:
        Cadena con el formato: YYYY-MM-DD_HH-MM-SS
    """
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def asegurar_directorio(ruta: str) -> Path:
    """
    Crea un directorio si no existe.
    
    Args:
        ruta: Ruta del directorio
    
    Returns:
        Objeto Path del directorio
    """
    ruta_path = Path(ruta)
    ruta_path.mkdir(parents=True, exist_ok=True)
    return ruta_path
