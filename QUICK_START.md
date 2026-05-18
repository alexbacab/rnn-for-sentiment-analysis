# 🚀 Guía Rápida - Primeros Pasos

## Opción 1: Inicialización Automática (Recomendado)

```bash
# Desde el directorio Unit5/
python setup.py
```

Esto automáticamente:
- ✅ Verifica versión de Python (3.8+)
- ✅ Instala todas las dependencias
- ✅ Crea directorios necesarios
- ✅ Valida que los módulos se importan correctamente

---

## Opción 2: Pasos Manuales

### 1️⃣ Instalar Dependencias
```bash
cd Unit5
pip install -r requirements.txt
```

### 2️⃣ Crear Dataset (Elige Una Opción)

**A. Dataset pequeño de ejemplo (5 min, para pruebas):**
```bash
python src/data/download_data.py --ejemplo --salida data/raw/reviews.csv
```

**B. Dataset completo (15-20 min, ~200 MB):**
```bash
python src/data/download_data.py --cantidad 50000 --idioma en --salida data/raw/reviews.csv
```

### 3️⃣ Preprocesar Datos (5-10 min)
```bash
python src/data/preprocess.py \
  --entrada data/raw/reviews.csv \
  --salida data/processed \
  --max_longitud 200 \
  --vocab_size 5000
```

### 4️⃣ Entrenar Modelo (10-30 min en CPU)
```bash
python src/train.py \
  --datos data/processed \
  --salida . \
  --epochs 10 \
  --batch_size 128
```

### 5️⃣ Evaluar Modelo (2-5 min)
```bash
python src/evaluate.py \
  --modelo modelo_final.h5 \
  --datos data/processed \
  --salida .
```

---

## ⚡ Atajo: Ejecutar Todo el Pipeline

**En Linux/Mac (crear archivo `run_pipeline.sh`):**
```bash
#!/bin/bash
python setup.py
python src/data/download_data.py --ejemplo --salida data/raw/reviews.csv
python src/data/preprocess.py --entrada data/raw/reviews.csv --salida data/processed
python src/train.py --datos data/processed --salida . --epochs 3
python src/evaluate.py --modelo modelo_final.h5 --datos data/processed --salida .
```

**En Windows (crear archivo `run_pipeline.ps1`):**
```powershell
python setup.py
python src/data/download_data.py --ejemplo --salida data/raw/reviews.csv
python src/data/preprocess.py --entrada data/raw/reviews.csv --salida data/processed
python src/train.py --datos data/processed --salida . --epochs 3
python src/evaluate.py --modelo modelo_final.h5 --datos data/processed --salida .
```

---

## 📊 Archivos de Salida Generados

```
Unit5/
├── data/
│   └── processed/
│       ├── X_train.npy              # Datos de entrenamiento vectorizados
│       ├── X_val.npy                # Datos de validación vectorizados
│       ├── X_test.npy               # Datos de prueba vectorizados
│       ├── y_train.npy              # Etiquetas de entrenamiento
│       ├── y_val.npy                # Etiquetas de validación
│       ├── y_test.npy               # Etiquetas de prueba
│       ├── info_preprocesamiento.json
│       └── vectorizador_config.pkl
├── checkpoints/
│   └── mejor_modelo.h5              # Mejor modelo durante entrenamiento
├── modelo_final.h5                  # Modelo final entrenado
├── training_report.json             # Métricas de entrenamiento
├── evaluation_report.json           # Métricas de evaluación
└── confusion_matrix.png             # Visualización de matriz de confusión
```

---

## 🔧 Solución de Problemas Rápida

| Problema | Solución |
|----------|----------|
| "ModuleNotFoundError: tensorflow" | `pip install tensorflow --upgrade` |
| Entrenamiento muy lento | Usa `--epochs 2` y `--cantidad 10000` |
| "CUDA not found" | Normal, usará CPU. Ignora el mensaje. |
| Error de memoria | Reduce `--batch_size` a 64 o 32 |
| Conexión bloqueada (datos) | Usa `--ejemplo` en lugar de descargar |

---

## 📖 Documentación Completa

- **README.md**: Descripción detallada del proyecto
- **src/utils.py**: Funciones auxiliares y utilidades
- **src/models/model.py**: Arquitectura del modelo RNN
- **src/train.py**: Script de entrenamiento (con `--help`)
- **src/evaluate.py**: Script de evaluación (con `--help`)
- **report/report.md**: Informe final (máximo 2 páginas)

---

## 💡 Ejemplos Adicionales

### Entrenar con hiperparámetros personalizados
```bash
python src/train.py \
  --datos data/processed \
  --epochs 20 \
  --batch_size 64 \
  --dim_embedding 256 \
  --lstm_units 256 \
  --dropout 0.3
```

### Evaluar modelo existente sin reentrenamiento
```bash
python src/evaluate.py \
  --modelo checkpoints/mejor_modelo.h5 \
  --datos data/processed \
  --salida resultados/
```

---

## 📝 Notas Importantes

- ⚠️ El entrenamiento en CPU tarda 30-60 minutos. Sé paciente.
- ⚠️ Se requieren ~5 GB de espacio libre (datos + modelos)
- ✅ Todos los comentarios están en español como se solicitó
- ✅ Compatible con Windows, Mac y Linux
- ✅ Usa solo CPU (no requiere CUDA/GPU)

---

**¿Preguntas?** Revisa [README.md](README.md) para más detalles.
