"""
Script para entrenar el modelo RNN de análisis de sentimiento.
Carga datos preprocesados, entrena el modelo, guarda checkpoints y el modelo final.
"""

import argparse
import os
import json
import numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
import sys

# Agregar ruta del proyecto para importar módulos locales
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (
    configurar_logging,
    guardar_reporte,
    asegurar_directorio,
    crear_timestamp
)
from models.model import crear_modelo_rnn


def cargar_datos_preprocesados(ruta_datos: str) -> tuple:
    """
    Carga los datos preprocesados desde archivos NumPy.
    
    Args:
        ruta_datos: Directorio con datos preprocesados
    
    Returns:
        Tupla con (X_train, y_train, X_val, y_val, info_preprocesamiento)
    """
    X_train = np.load(os.path.join(ruta_datos, 'X_train.npy'))
    y_train = np.load(os.path.join(ruta_datos, 'y_train.npy'))
    X_val = np.load(os.path.join(ruta_datos, 'X_val.npy'))
    y_val = np.load(os.path.join(ruta_datos, 'y_val.npy'))
    
    # Cargar información de preprocesamiento
    with open(os.path.join(ruta_datos, 'info_preprocesamiento.json'), 'r') as f:
        info = json.load(f)
    
    return X_train, y_train, X_val, y_val, info


def crear_callbacks(directorio_checkpoint: str, paciencia: int = 3) -> list:
    """
    Crea los callbacks para el entrenamiento.
    
    Callbacks incluidos:
    - ModelCheckpoint: Guarda el mejor modelo durante el entrenamiento
    - EarlyStopping: Detiene el entrenamiento si no hay mejora
    - ReduceLROnPlateau: Reduce el learning rate si no hay mejora
    - TensorBoard: Logging para visualización (opcional)
    
    Args:
        directorio_checkpoint: Directorio para guardar checkpoints
        paciencia: Número de épocas sin mejora antes de detener (default: 3)
    
    Returns:
        Lista de callbacks
    """
    asegurar_directorio(directorio_checkpoint)
    
    # Callback para guardar el mejor modelo
    checkpoint_callback = keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(directorio_checkpoint, 'mejor_modelo.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1,
        mode='max'
    )
    
    # Callback para early stopping
    early_stopping_callback = keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=paciencia,
        restore_best_weights=True,
        verbose=1,
        mode='max'
    )
    
    # Callback para reducir learning rate
    reduce_lr_callback = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=0.00001,
        verbose=1
    )
    
    return [checkpoint_callback, early_stopping_callback, reduce_lr_callback]


def entrenar_modelo(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    info_preprocesamiento: dict,
    epochs: int = 10,
    batch_size: int = 128,
    tamaño_vocabulario: int = 5000,
    dim_embedding: int = 128,
    unidades_lstm: int = 128,
    dropout: float = 0.5,
    directorio_salida: str = "."
) -> tuple:
    """
    Entrena el modelo RNN.
    
    Args:
        X_train: Datos de entrenamiento vectorizados
        y_train: Etiquetas de entrenamiento
        X_val: Datos de validación vectorizados
        y_val: Etiquetas de validación
        info_preprocesamiento: Información del preprocesamiento
        epochs: Número de épocas (default: 10)
        batch_size: Tamaño del batch (default: 128)
        tamaño_vocabulario: Tamaño del vocabulario (default: 5000)
        dim_embedding: Dimensión de embedding (default: 128)
        unidades_lstm: Unidades LSTM (default: 128)
        dropout: Tasa de dropout (default: 0.5)
        directorio_salida: Directorio para guardar modelo y checkpoints
    
    Returns:
        Tupla con (modelo, historial)
    """
    logger = configurar_logging()
    logger.info("Iniciando entrenamiento del modelo...")
    
    # Crear directorio de salida
    asegurar_directorio(directorio_salida)
    
    # Información del modelo
    num_clases = info_preprocesamiento['num_clases']
    max_longitud = info_preprocesamiento['max_longitud']
    
    print("\n" + "="*80)
    print("PARÁMETROS DE ENTRENAMIENTO")
    print("="*80)
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Tamaño de vocabulario: {tamaño_vocabulario}")
    print(f"Dimensión de embedding: {dim_embedding}")
    print(f"Unidades LSTM: {unidades_lstm}")
    print(f"Dropout: {dropout}")
    print(f"Número de clases: {num_clases}")
    print(f"Longitud máxima: {max_longitud}")
    print(f"Muestras de entrenamiento: {len(X_train)}")
    print(f"Muestras de validación: {len(X_val)}")
    print("="*80 + "\n")
    
    # Crear modelo
    logger.info("Creando modelo RNN...")
    modelo = crear_modelo_rnn(
        tamaño_vocabulario=tamaño_vocabulario,
        dim_embedding=dim_embedding,
        unidades_lstm=unidades_lstm,
        dropout=dropout,
        num_clases=num_clases,
        max_longitud=max_longitud
    )
    
    # Imprimir resumen del modelo
    modelo.summary()
    
    # Crear directorio para checkpoints
    directorio_checkpoint = os.path.join(directorio_salida, "checkpoints")
    callbacks = crear_callbacks(directorio_checkpoint, paciencia=3)
    
    # Entrenar modelo
    logger.info("Entrenando modelo...")
    print("\n" + "="*80)
    print("INICIANDO ENTRENAMIENTO")
    print("="*80 + "\n")
    
    historial = modelo.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    logger.info("Entrenamiento completado")
    
    # Guardar modelo final
    ruta_modelo_final = os.path.join(directorio_salida, "modelo_final.h5")
    modelo.save(ruta_modelo_final)
    logger.info(f"Modelo final guardado en: {ruta_modelo_final}")
    
    return modelo, historial


def guardar_historial_entrenamiento(
    historial,
    directorio_salida: str = ".",
    nombre_archivo: str = "training_report.json"
) -> None:
    """
    Guarda el historial de entrenamiento en formato JSON.
    
    Args:
        historial: Objeto de historial de Keras
        directorio_salida: Directorio donde guardar el reporte
        nombre_archivo: Nombre del archivo de reporte
    """
    logger = configurar_logging()
    
    # Convertir historial a diccionario
    reporte = {
        'epochs': len(historial.history['loss']),
        'train_loss': historial.history['loss'],
        'val_loss': historial.history['val_loss'],
        'train_accuracy': historial.history['accuracy'],
        'val_accuracy': historial.history['val_accuracy']
    }
    
    # Guardar reporte
    ruta_reporte = os.path.join(directorio_salida, nombre_archivo)
    guardar_reporte(reporte, ruta_reporte)
    logger.info(f"Historial de entrenamiento guardado en: {ruta_reporte}")
    
    # Mostrar resumen de métricas
    print("\n" + "="*80)
    print("RESUMEN DE MÉTRICAS DE ENTRENAMIENTO")
    print("="*80)
    print(f"Total de épocas entrenadas: {reporte['epochs']}")
    print(f"Pérdida final (entrenamiento): {reporte['train_loss'][-1]:.4f}")
    print(f"Pérdida final (validación): {reporte['val_loss'][-1]:.4f}")
    print(f"Precisión final (entrenamiento): {reporte['train_accuracy'][-1]:.4f}")
    print(f"Precisión final (validación): {reporte['val_accuracy'][-1]:.4f}")
    print("="*80 + "\n")


def main():
    """
    Función principal para ejecutar el entrenamiento.
    """
    parser = argparse.ArgumentParser(
        description='Entrena el modelo RNN para análisis de sentimiento'
    )
    parser.add_argument(
        '--datos',
        type=str,
        required=True,
        help='Directorio con datos preprocesados (requerido)'
    )
    parser.add_argument(
        '--salida',
        type=str,
        default='.',
        help='Directorio de salida para modelo y checkpoints (default: .)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=10,
        help='Número de épocas (default: 10)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=128,
        help='Tamaño del batch (default: 128)'
    )
    parser.add_argument(
        '--dim_embedding',
        type=int,
        default=128,
        help='Dimensión de embedding (default: 128)'
    )
    parser.add_argument(
        '--lstm_units',
        type=int,
        default=128,
        help='Unidades LSTM (default: 128)'
    )
    parser.add_argument(
        '--dropout',
        type=float,
        default=0.5,
        help='Tasa de dropout (default: 0.5)'
    )
    
    args = parser.parse_args()
    
    # Cargar datos
    logger = configurar_logging()
    logger.info(f"Cargando datos desde: {args.datos}")
    X_train, y_train, X_val, y_val, info = cargar_datos_preprocesados(args.datos)
    
    # Entrenar modelo
    modelo, historial = entrenar_modelo(
        X_train, y_train, X_val, y_val, info,
        epochs=args.epochs,
        batch_size=args.batch_size,
        dim_embedding=args.dim_embedding,
        unidades_lstm=args.lstm_units,
        dropout=args.dropout,
        directorio_salida=args.salida
    )
    
    # Guardar historial
    guardar_historial_entrenamiento(historial, directorio_salida=args.salida)


if __name__ == "__main__":
    main()
