"""
Script para evaluar el modelo RNN entrenado.
Calcula métricas en el conjunto de prueba, genera matriz de confusión y ejemplos de predicción.
"""

import argparse
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
import sys

# Agregar ruta del proyecto para importar módulos locales
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import configurar_logging, guardar_reporte, crear_mapeo_clases


def cargar_datos_preprocesados(ruta_datos: str) -> tuple:
    """
    Carga los datos de prueba preprocesados.
    
    Args:
        ruta_datos: Directorio con datos preprocesados
    
    Returns:
        Tupla con (X_test, y_test, info_preprocesamiento)
    """
    X_test = np.load(os.path.join(ruta_datos, 'X_test.npy'))
    y_test = np.load(os.path.join(ruta_datos, 'y_test.npy'))
    
    # Cargar información de preprocesamiento
    with open(os.path.join(ruta_datos, 'info_preprocesamiento.json'), 'r') as f:
        info = json.load(f)
    
    return X_test, y_test, info


def evaluar_modelo(
    modelo,
    X_test: np.ndarray,
    y_test: np.ndarray,
    mapeo_idx_a_etiqueta: dict
) -> dict:
    """
    Evalúa el modelo en el conjunto de prueba.
    
    Calcula:
    - Precisión global
    - Precisión, recall y F1-score por clase
    - Matriz de confusión
    
    Args:
        modelo: Modelo Keras entrenado
        X_test: Datos de prueba
        y_test: Etiquetas de prueba
        mapeo_idx_a_etiqueta: Mapeo de índices a etiquetas
    
    Returns:
        Diccionario con todas las métricas
    """
    logger = configurar_logging()
    logger.info("Evaluando modelo en conjunto de prueba...")
    
    # Realizar predicciones
    predicciones_proba = modelo.predict(X_test)
    predicciones = np.argmax(predicciones_proba, axis=1)
    
    # Calcular métricas
    accuracy = accuracy_score(y_test, predicciones)
    
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, predicciones, average=None, labels=list(range(len(mapeo_idx_a_etiqueta))), zero_division=0
    )
    
    # Matriz de confusión
    matriz_confusion = confusion_matrix(y_test, predicciones, labels=list(range(len(mapeo_idx_a_etiqueta))))
    
    # Reporte de clasificación
    reporte_clasificacion = classification_report(
        y_test, predicciones,
        target_names=list(mapeo_idx_a_etiqueta.values()),
        labels=list(range(len(mapeo_idx_a_etiqueta))),
        zero_division=0,
        output_dict=True
    )
    
    # Crear diccionario de resultados
    resultados = {
        'accuracy_global': float(accuracy),
        'matriz_confusion': matriz_confusion.tolist(),
        'metricas_por_clase': {}
    }
    
    # Agregar métricas por clase
    for idx, etiqueta in mapeo_idx_a_etiqueta.items():
        resultados['metricas_por_clase'][etiqueta] = {
            'precision': float(precision[idx]),
            'recall': float(recall[idx]),
            'f1_score': float(f1[idx]),
            'support': int(support[idx])
        }
    
    # Mostrar resultados
    print("\n" + "="*80)
    print("RESULTADOS DE EVALUACIÓN")
    print("="*80)
    print(f"Precisión Global: {accuracy:.4f}")
    print("\nMétricas por Clase:")
    for etiqueta, metricas in resultados['metricas_por_clase'].items():
        print(f"\n{etiqueta.upper()}:")
        print(f"  Precision: {metricas['precision']:.4f}")
        print(f"  Recall: {metricas['recall']:.4f}")
        print(f"  F1-Score: {metricas['f1_score']:.4f}")
        print(f"  Muestras: {metricas['support']}")
    
    print("\n" + "="*80)
    print("MATRIZ DE CONFUSIÓN")
    print("="*80)
    print(matriz_confusion)
    print("="*80 + "\n")
    
    logger.info("Evaluación completada")
    
    return resultados, predicciones, predicciones_proba


def generar_matriz_confusion_visual(
    matriz_confusion: np.ndarray,
    mapeo_idx_a_etiqueta: dict,
    ruta_salida: str = "confusion_matrix.png"
) -> None:
    """
    Genera una visualización de la matriz de confusión.
    
    Args:
        matriz_confusion: Matriz de confusión de scikit-learn
        mapeo_idx_a_etiqueta: Mapeo de índices a etiquetas
        ruta_salida: Ruta donde guardar la imagen
    """
    logger = configurar_logging()
    logger.info(f"Generando matriz de confusión en: {ruta_salida}")
    
    # Etiquetas
    etiquetas = [mapeo_idx_a_etiqueta[i] for i in sorted(mapeo_idx_a_etiqueta.keys())]
    
    # Crear figura
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matriz_confusion,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=etiquetas,
        yticklabels=etiquetas,
        cbar_kws={'label': 'Frecuencia'}
    )
    plt.title('Matriz de Confusión - Análisis de Sentimiento')
    plt.ylabel('Etiqueta Real')
    plt.xlabel('Etiqueta Predicha')
    plt.tight_layout()
    plt.savefig(ruta_salida, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Imagen guardada en: {ruta_salida}")


def mostrar_ejemplos_prediccion(
    X_test: np.ndarray,
    y_test: np.ndarray,
    predicciones: np.ndarray,
    predicciones_proba: np.ndarray,
    mapeo_idx_a_etiqueta: dict,
    num_ejemplos: int = 5
) -> None:
    """
    Muestra ejemplos de predicciones correctas e incorrectas.
    
    Args:
        X_test: Datos de prueba vectorizados
        y_test: Etiquetas reales
        predicciones: Predicciones del modelo
        predicciones_proba: Probabilidades de predicción
        mapeo_idx_a_etiqueta: Mapeo de índices a etiquetas
        num_ejemplos: Número de ejemplos a mostrar (default: 5)
    """
    logger = configurar_logging()
    
    print("\n" + "="*80)
    print("EJEMPLOS DE PREDICCIONES CORRECTAS")
    print("="*80)
    
    # Buscar predicciones correctas
    correctas = np.where(predicciones == y_test)[0]
    ejemplos_correctas = np.random.choice(correctas, min(num_ejemplos, len(correctas)), replace=False)
    
    for i, idx in enumerate(ejemplos_correctas):
        etiqueta_real = mapeo_idx_a_etiqueta[y_test[idx]]
        etiqueta_pred = mapeo_idx_a_etiqueta[predicciones[idx]]
        confianza = predicciones_proba[idx][predicciones[idx]]
        
        print(f"\nEjemplo {i+1}:")
        print(f"  Etiqueta Real: {etiqueta_real}")
        print(f"  Predicción: {etiqueta_pred}")
        print(f"  Confianza: {confianza:.4f}")
    
    print("\n" + "="*80)
    print("EJEMPLOS DE PREDICCIONES INCORRECTAS")
    print("="*80)
    
    # Buscar predicciones incorrectas
    incorrectas = np.where(predicciones != y_test)[0]
    
    if len(incorrectas) > 0:
        ejemplos_incorrectas = np.random.choice(incorrectas, min(num_ejemplos, len(incorrectas)), replace=False)
        
        for i, idx in enumerate(ejemplos_incorrectas):
            etiqueta_real = mapeo_idx_a_etiqueta[y_test[idx]]
            etiqueta_pred = mapeo_idx_a_etiqueta[predicciones[idx]]
            confianza = predicciones_proba[idx][predicciones[idx]]
            
            print(f"\nEjemplo {i+1}:")
            print(f"  Etiqueta Real: {etiqueta_real}")
            print(f"  Predicción: {etiqueta_pred}")
            print(f"  Confianza: {confianza:.4f}")
    else:
        print("\n¡No hay predicciones incorrectas!")
    
    print("\n" + "="*80 + "\n")


def main():
    """
    Función principal para ejecutar la evaluación.
    """
    parser = argparse.ArgumentParser(
        description='Evalúa el modelo RNN entrenado'
    )
    parser.add_argument(
        '--modelo',
        type=str,
        required=True,
        help='Ruta del modelo entrenado (archivo .h5)'
    )
    parser.add_argument(
        '--datos',
        type=str,
        required=True,
        help='Directorio con datos preprocesados'
    )
    parser.add_argument(
        '--salida',
        type=str,
        default='.',
        help='Directorio de salida para reportes y visualizaciones (default: .)'
    )
    
    args = parser.parse_args()
    
    logger = configurar_logging()
    
    # Cargar modelo
    logger.info(f"Cargando modelo desde: {args.modelo}")
    modelo = keras.models.load_model(args.modelo)
    
    # Cargar datos
    logger.info(f"Cargando datos desde: {args.datos}")
    X_test, y_test, info = cargar_datos_preprocesados(args.datos)
    
    # Crear mapeo de clases
    _, mapeo_idx_a_etiqueta = crear_mapeo_clases()
    
    # Evaluar modelo
    resultados, predicciones, predicciones_proba = evaluar_modelo(
        modelo, X_test, y_test, mapeo_idx_a_etiqueta
    )
    
    # Guardar resultados
    ruta_reporte = os.path.join(args.salida, 'evaluation_report.json')
    guardar_reporte(resultados, ruta_reporte)
    
    # Generar visualización de matriz de confusión
    matriz_confusion = np.array(resultados['matriz_confusion'])
    ruta_matriz_visual = os.path.join(args.salida, 'confusion_matrix.png')
    generar_matriz_confusion_visual(matriz_confusion, mapeo_idx_a_etiqueta, ruta_matriz_visual)
    
    # Mostrar ejemplos de predicción
    mostrar_ejemplos_prediccion(
        X_test, y_test, predicciones, predicciones_proba,
        mapeo_idx_a_etiqueta, num_ejemplos=5
    )
    
    logger.info("Evaluación completada exitosamente")


if __name__ == "__main__":
    main()
