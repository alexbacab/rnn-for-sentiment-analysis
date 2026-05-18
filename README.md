# RNN - Red Neuronal Recurrente para Análisis de Sentimiento

Proyecto práctico de implementación de una Red Neuronal Recurrente (RNN) con LSTM bidireccional para análisis de sentimiento de reseñas de texto.

## 📋 Descripción del Proyecto

Este proyecto implementa un modelo de aprendizaje profundo basado en LSTM (Long Short-Term Memory) para clasificar reseñas de productos en tres categorías de sentimiento:
- **Negativo**: Reseñas de 1-2 estrellas
- **Neutral**: Reseñas de 3 estrellas
- **Positivo**: Reseñas de 4-5 estrellas

## 📁 Estructura del Proyecto

```
Unit5/
├── src/                           # Código fuente
│   ├── data/                      # Módulos de descarga y preprocesamiento
│   │   ├── download_data.py       # Descargar dataset de Amazon Reviews
│   │   └── preprocess.py          # Limpieza, tokenización y vectorización
│   ├── models/                    # Módulos de modelo
│   │   └── model.py               # Arquitectura del modelo RNN
│   ├── train.py                   # Script de entrenamiento
│   ├── evaluate.py                # Script de evaluación
│   └── utils.py                   # Funciones auxiliares
├── data/                          # Datos (no incluidos en repo)
│   ├── raw/                       # Datos sin procesar
│   └── processed/                 # Datos preprocesados (vectorizados)
├── checkpoints/                   # Modelos guardados durante entrenamiento
├── report/                        # Informe final
│   └── report.md                  # Reporte de máximo 2 páginas
├── requirements.txt               # Dependencias del proyecto
└── README.md                      # Este archivo

## 🚀 Inicio Rápido

### 1. Instalación de Dependencias

```bash
pip install -r requirements.txt
```

### 2. Descarga de Datos

**Opción A: Descargar dataset completo de Amazon Reviews**

```bash
python src/data/download_data.py \
  --cantidad 50000 \
  --idioma en \
  --salida data/raw/amazon_reviews.csv
```

**Opción B: Crear dataset de ejemplo pequeño (para pruebas rápidas)**

```bash
python src/data/download_data.py \
  --ejemplo \
  --salida data/raw/amazon_reviews.csv
```

### 3. Preprocesamiento de Datos

```bash
python src/data/preprocess.py \
  --entrada data/raw/amazon_reviews.csv \
  --salida data/processed \
  --max_longitud 200 \
  --vocab_size 5000
```

Este script:
- Limpia los textos (minúsculas, elimina URLs, HTML, caracteres especiales)
- Balancean las clases de sentimiento
- Crea splits train/val/test (70%/10%/20%)
- Vectoriza los textos usando `TextVectorization`
- Guarda los datos procesados en formato NumPy

### 4. Entrenamiento del Modelo

```bash
python src/train.py \
  --datos data/processed \
  --salida . \
  --epochs 10 \
  --batch_size 128 \
  --dim_embedding 128 \
  --lstm_units 128 \
  --dropout 0.5
```

Produce:
- `modelo_final.h5` - Modelo entrenado
- `checkpoints/mejor_modelo.h5` - Mejor modelo guardado durante el entrenamiento
- `training_report.json` - Métricas de entrenamiento

### 5. Evaluación del Modelo

```bash
python src/evaluate.py \
  --modelo modelo_final.h5 \
  --datos data/processed \
  --salida .
```

Produce:
- `evaluation_report.json` - Métricas detalladas
- `confusion_matrix.png` - Visualización de matriz de confusión
- Ejemplos de predicciones correctas e incorrectas

## 📊 Arquitectura del Modelo

```
ENTRADA (Secuencia de palabras, max 200)
    ↓
EMBEDDING (128 dimensiones)
    ↓
DROPOUT (0.5)
    ↓
LSTM BIDIRECCIONAL (128 unidades)
    ↓
DROPOUT (0.5)
    ↓
DENSA (64 unidades, ReLU)
    ↓
DROPOUT (0.5)
    ↓
SOFTMAX (3 clases: negativo, neutral, positivo)
    ↓
SALIDA (Probabilidades para cada clase)
```

## 📌 Parámetros Configurables

| Parámetro | Default | Descripción |
|-----------|---------|-------------|
| `epochs` | 10 | Número de épocas de entrenamiento |
| `batch_size` | 128 | Tamaño del batch |
| `dim_embedding` | 128 | Dimensionalidad de los vectores de embedding |
| `lstm_units` | 128 | Número de unidades en la capa LSTM |
| `dropout` | 0.5 | Tasa de dropout para regularización |
| `max_longitud` | 200 | Longitud máxima de secuencias |
| `vocab_size` | 5000 | Tamaño del vocabulario |

## 🔄 Pipeline Completo (Script de Ejecución)

Para ejecutar todo el pipeline de una vez (en Linux/Mac):

```bash
#!/bin/bash

echo "1. Descargando datos..."
python src/data/download_data.py --cantidad 50000 --idioma en --salida data/raw/amazon_reviews.csv

echo "2. Preprocesando datos..."
python src/data/preprocess.py --entrada data/raw/amazon_reviews.csv --salida data/processed

echo "3. Entrenando modelo..."
python src/train.py --datos data/processed --salida . --epochs 10 --batch_size 128

echo "4. Evaluando modelo..."
python src/evaluate.py --modelo modelo_final.h5 --datos data/processed --salida .

echo "¡Pipeline completado!"
```

En PowerShell (Windows), crear un archivo `.ps1` con los comandos similares.

## 📈 Resultados Esperados

- **Precisión**: 85-90% en el conjunto de prueba
- **Tiempo de entrenamiento**: 30-60 minutos (CPU) o 5-10 minutos (GPU)
- **Tamaño del modelo**: ~5-10 MB

## 🛠️ Detalles de Implementación

### Preprocesamiento
- **Limpieza**: Minúsculas, eliminación de URLs, HTML, caracteres especiales
- **Tokenización**: Usando `TextVectorization` de Keras
- **Vectorización**: Índices de palabras con padding a 200 tokens
- **Balanceo**: Estratificado por sentimiento

### Entrenamiento
- **Optimizer**: Adam (learning rate = 0.001)
- **Función de pérdida**: Sparse Categorical Crossentropy
- **Métrica**: Accuracy
- **Early Stopping**: Paciencia de 3 épocas sin mejora
- **Reducción de LR**: Factor 0.5 si no hay mejora en 2 épocas

### Evaluación
- **Precisión, Recall, F1-Score**: Por clase
- **Matriz de Confusión**: Visualización con heatmap
- **Ejemplos**: Predicciones correctas e incorrectas

## 📝 Dependencias Principales

| Paquete | Versión | Propósito |
|---------|---------|----------|
| TensorFlow | >=2.10 | Framework de aprendizaje profundo |
| Keras | >=2.10 | API de alto nivel para redes neuronales |
| Pandas | >=1.5 | Manipulación de datos |
| NumPy | >=1.23 | Computación numérica |
| Scikit-learn | >=1.2 | Métricas y utilidades ML |
| Matplotlib | >=3.7 | Visualización |
| Seaborn | >=0.12 | Visualización estadística |
| Datasets | >=2.10 | Descargar datasets de Hugging Face |

## ⚠️ Requisitos del Sistema

- **Python**: 3.8+
- **Memoria RAM**: 8 GB mínimo (16 GB recomendado)
- **Almacenamiento**: 5 GB para dataset completo + modelos
- **GPU** (opcional): CUDA 11.8+ para TensorFlow GPU

## 🐛 Solución de Problemas

### Error: "ModuleNotFoundError: No module named 'tensorflow'"

```bash
pip install tensorflow --upgrade
```

### Error: "Conexión rechazada al descargar dataset"

Asegúrate de tener acceso a internet. Si está bloqueado, descarga manualmente desde:
https://huggingface.co/datasets/amazon_reviews_multi

### Entrenamiento muy lento (CPU)

- Reduce `--cantidad` para usar menos datos
- Reduce `--batch_size` para usar menos memoria
- Reduce `--epochs` para entrenar menos tiempo
- Considera usar GPU si está disponible

## 📄 Informe Final

Ver [report/report.md](report/report.md) para el informe completo del proyecto (máximo 2 páginas).

## 👨‍💻 Autor

Proyecto RNN para Análisis de Sentimiento - Diplomado en IA (ING1924)

## 📚 Referencias

- [TensorFlow RNN Documentation](https://www.tensorflow.org/guide/rnn)
- [LSTM Paper - Hochreiter & Schmidhuber (1997)](https://www.bioinf.jku.at/publications/older/3477.pdf)
- [Amazon Reviews Multi Dataset](https://huggingface.co/datasets/amazon_reviews_multi)
