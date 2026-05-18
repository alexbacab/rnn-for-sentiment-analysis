"""
Módulo con la definición de la arquitectura del modelo RNN para análisis de sentimiento.
Implementa una red neuronal con capas de Embedding, LSTM bidireccional y capas densas.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Sequential
from typing import Optional, Tuple


def crear_modelo_rnn(
    tamaño_vocabulario: int,
    dim_embedding: int = 128,
    unidades_lstm: int = 128,
    dropout: float = 0.5,
    num_clases: int = 3,
    max_longitud: int = 200
) -> keras.Model:
    """
    Crea un modelo RNN bidireccional para análisis de sentimiento.
    
    Arquitectura:
    - Capa de Embedding: Convierte índices de palabras a vectores densos
    - Capa de Dropout: Regularización para evitar overfitting
    - Capa LSTM Bidireccional: Procesa secuencias en ambas direcciones
    - Capa de Dropout: Regularización adicional
    - Capa Densa: Extrae características de alto nivel
    - Capa de Salida: Softmax para clasificación multiclase (3 sentimientos)
    
    Args:
        tamaño_vocabulario: Número de palabras únicas en el vocabulario
        dim_embedding: Dimensionalidad de los vectores de embedding (default: 128)
        unidades_lstm: Número de unidades en la capa LSTM (default: 128)
        dropout: Tasa de dropout (default: 0.5)
        num_clases: Número de clases de sentimiento (default: 3)
        max_longitud: Longitud máxima de las secuencias (default: 200)
    
    Returns:
        Modelo Keras compilado y listo para entrenar
    """
    modelo = Sequential([
        # Capa de entrada con especificación de longitud variable
        layers.Input(shape=(max_longitud,)),
        
        # Capa de embedding: convierte índices de palabras a vectores densos
        layers.Embedding(
            input_dim=tamaño_vocabulario,
            output_dim=dim_embedding,
            mask_zero=True  # Ignora el padding (índice 0)
        ),
        
        # Dropout para regularización
        layers.Dropout(dropout),
        
        # Capa LSTM bidireccional: procesa la secuencia en ambas direcciones
        layers.Bidirectional(
            layers.LSTM(unidades_lstm, return_sequences=False)
        ),
        
        # Dropout adicional
        layers.Dropout(dropout),
        
        # Capa densa con activación ReLU
        layers.Dense(64, activation='relu'),
        
        # Dropout antes de la salida
        layers.Dropout(dropout),
        
        # Capa de salida con softmax para clasificación multiclase
        layers.Dense(num_clases, activation='softmax')
    ])
    
    # Compilación del modelo
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',  # Para índices de clase (no one-hot)
        metrics=['accuracy']
    )
    
    return modelo


def crear_modelo_rnn_simple(
    tamaño_vocabulario: int,
    dim_embedding: int = 64,
    unidades_lstm: int = 64,
    num_clases: int = 3,
    max_longitud: int = 200
) -> keras.Model:
    """
    Crea una versión simplificada del modelo RNN (sin LSTM bidireccional ni capas densas adicionales).
    Útil para entrenamiento rápido en conjuntos de datos pequeños o para experimentación.
    
    Args:
        tamaño_vocabulario: Número de palabras únicas en el vocabulario
        dim_embedding: Dimensionalidad de los vectores de embedding (default: 64)
        unidades_lstm: Número de unidades en la capa LSTM (default: 64)
        num_clases: Número de clases de sentimiento (default: 3)
        max_longitud: Longitud máxima de las secuencias (default: 200)
    
    Returns:
        Modelo Keras compilado y listo para entrenar
    """
    modelo = Sequential([
        layers.Input(shape=(max_longitud,)),
        
        # Capa de embedding
        layers.Embedding(
            input_dim=tamaño_vocabulario,
            output_dim=dim_embedding,
            mask_zero=True
        ),
        
        # Capa LSTM simple
        layers.LSTM(unidades_lstm),
        
        # Capa densa
        layers.Dense(32, activation='relu'),
        
        # Capa de salida
        layers.Dense(num_clases, activation='softmax')
    ])
    
    # Compilación
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return modelo


def imprimir_resumen_modelo(modelo: keras.Model) -> None:
    """
    Imprime un resumen detallado de la arquitectura del modelo.
    
    Args:
        modelo: Modelo Keras a resumir
    """
    print("\n" + "="*80)
    print("RESUMEN DEL MODELO RNN PARA ANÁLISIS DE SENTIMIENTO")
    print("="*80)
    modelo.summary()
    print("="*80 + "\n")
