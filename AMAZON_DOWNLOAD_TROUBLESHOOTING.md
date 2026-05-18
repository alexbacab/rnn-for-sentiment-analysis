# 🔧 Guía de Solución de Problemas - Descarga de Amazon Reviews

## ❌ Error Common: "Connection Refused" o "HTTPError"

Si obtuviste este error al ejecutar `download_data.py`, aquí están las soluciones:

---

## Opción 1: Usar Script con Reintentos (RECOMENDADO)

```bash
python src/data/download_data_retry.py \
  --cantidad 50000 \
  --idioma en \
  --salida data/raw/amazon_reviews.csv \
  --reintentos 5
```

Este script:
- ✅ Reintenta automáticamente si falla
- ✅ Espera progresivamente entre intentos (5s, 10s, 15s)
- ✅ Mejor manejo de errores de conexión

---

## Opción 2: Usar VPN o Proxy

Si tu conexión está bloqueada:

**Windows - Setear proxy HTTP:**
```bash
set HTTP_PROXY=http://proxy_address:port
set HTTPS_PROXY=https://proxy_address:port
python src/data/download_data_retry.py --cantidad 50000
```

**Linux/Mac - Setear proxy:**
```bash
export HTTP_PROXY=http://proxy_address:port
export HTTPS_PROXY=https://proxy_address:port
python src/data/download_data_retry.py --cantidad 50000
```

---

## Opción 3: Descargar Manualmente desde Hugging Face

**Paso 1**: Ve a https://huggingface.co/datasets/amazon_reviews_multi

**Paso 2**: Descarga el archivo CSV de inglés (en) desde la sección "Files and versions"

**Paso 3**: Extrae y coloca en `data/raw/amazon_reviews.csv`

**Paso 4**: Continúa con el preprocesamiento:
```bash
python src/data/preprocess.py --entrada data/raw/amazon_reviews.csv --salida data/processed
```

---

## Opción 4: Usar Kaggle API

Si tienes credenciales de Kaggle:

```bash
pip install kaggle

# Crear credenciales en ~/.kaggle/kaggle.json (o usar interfaz web)

kaggle datasets download -d nicapotato/spanish-reviews
unzip spanish-reviews.zip -d data/raw/
```

---

## Opción 5: Descargar Muestra Reducida

Si no puedes descargar el dataset completo, prueba con una muestra más pequeña:

```bash
python src/data/download_data_retry.py \
  --cantidad 10000 \
  --idioma en \
  --salida data/raw/amazon_reviews.csv
```

Esto debería ser más rápido y requerir menos ancho de banda.

---

## Opción 6: Verificar Conexión de Red

**Windows - Verificar conectividad:**
```bash
ping google.com
ping huggingface.co
```

**Si falla**: Tu conexión podría estar bloqueada. Intenta:
- Cambiar a una red diferente (WiFi ↔ Ethernet)
- Usar datos móviles si está disponible
- Esperar un tiempo y reintentar

---

## Guía Rápida de Errores Comunes

| Error | Solución |
|-------|----------|
| `ConnectionError` | Intenta con `download_data_retry.py` con más reintentos |
| `URLError` | Verifica tu conexión con `ping huggingface.co` |
| `TimeoutError` | Aumenta timeout o usa dataset más pequeño (`--cantidad 10000`) |
| `HTTPError 401/403` | El dataset podría requerir autenticación (usa `--idioma en`) |
| `MemoryError` | Dataset es muy grande, reduce con `--cantidad 5000` |
| `FileNotFoundError` | El directorio no existe, corre con permisos suficientes |

---

## ✅ Verificar Descarga Exitosa

Después de descargar, verifica que el archivo existe:

**Windows:**
```bash
dir data\raw\amazon_reviews.csv
Get-Item data\raw\amazon_reviews.csv | Select-Object Length
```

**Linux/Mac:**
```bash
ls -lh data/raw/amazon_reviews.csv
```

Deberías ver un archivo de ~150-200 MB para 50,000 reseñas.

---

## 🚀 Flujo Completo Recomendado

1. **Intenta descarga normal primero:**
   ```bash
   python src/data/download_data.py --cantidad 50000 --idioma en --salida data/raw/amazon_reviews.csv
   ```

2. **Si falla, intenta con reintentos:**
   ```bash
   python src/data/download_data_retry.py --cantidad 50000 --reintentos 5
   ```

3. **Si sigue fallando, descarga muestra pequeña:**
   ```bash
   python src/data/download_data_retry.py --cantidad 10000 --idioma en
   ```

4. **Si todo falla, descarga manualmente y coloca en `data/raw/`:**
   https://huggingface.co/datasets/amazon_reviews_multi

5. **Continúa con preprocesamiento:**
   ```bash
   python src/data/preprocess.py --entrada data/raw/amazon_reviews.csv --salida data/processed
   python src/train.py --datos data/processed --epochs 10
   ```

---

## 📞 Información Adicional

- **Dataset**: Amazon Reviews Multi (Hugging Face)
- **Tamaño**: ~50,000 reseñas ≈ 150-200 MB
- **Formato**: CSV (titulo, texto, estrellas, sentimiento)
- **Documentación**: https://huggingface.co/datasets/amazon_reviews_multi

---

## 💡 Alternativa: Usar Datos Ejemplo

Si no puedes descargar ningún dataset, siempre puedes entrenar con el dataset de ejemplo:

```bash
# Crear datos de ejemplo (es muy pequeño, solo para probar)
python src/data/download_data.py --ejemplo --salida data/raw/reviews.csv

# Preprocesar
python src/data/preprocess.py --entrada data/raw/reviews.csv --salida data/processed

# Entrenar (muy rápido con datos pequeños)
python src/train.py --datos data/processed --epochs 10

# Evaluar
python src/evaluate.py --modelo modelo_final.h5 --datos data/processed
```

**Nota**: El dataset de ejemplo solo tiene 8 muestras (2 por clase), por lo que el modelo no aprenderá bien. Es solo para verificar que el pipeline funciona correctamente.

---

¿Necesitas más ayuda? Ejecuta:
```bash
python src/data/download_data_retry.py --help
```
