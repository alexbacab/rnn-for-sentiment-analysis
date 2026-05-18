"""
Script auxiliar para inicializar el entorno del proyecto.
Instala dependencias, crea directorio de datos y valida la configuración.
"""

import os
import subprocess
import sys
from pathlib import Path


def verificar_python():
    """Verifica que la versión de Python sea 3.8 o superior."""
    if sys.version_info < (3, 8):
        print("❌ Error: Se requiere Python 3.8 o superior")
        sys.exit(1)
    print(f"✅ Python {sys.version.split()[0]} detectado")


def instalar_dependencias():
    """Instala las dependencias del proyecto."""
    print("\n📦 Instalando dependencias...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencias instaladas exitosamente")
    except subprocess.CalledProcessError:
        print("❌ Error al instalar dependencias")
        sys.exit(1)


def crear_directorios():
    """Crea los directorios necesarios para el proyecto."""
    directorios = [
        "data/raw",
        "data/processed",
        "checkpoints",
    ]
    
    print("\n📁 Creando directorios...")
    for directorio in directorios:
        Path(directorio).mkdir(parents=True, exist_ok=True)
        print(f"✅ Directorio creado: {directorio}")


def validar_imports():
    """Valida que todos los módulos principales pueden importarse."""
    print("\n🔍 Validando imports...")
    imports_requeridos = [
        "tensorflow",
        "keras",
        "pandas",
        "numpy",
        "sklearn",
        "matplotlib",
        "seaborn"
    ]
    
    for modulo in imports_requeridos:
        try:
            __import__(modulo)
            print(f"✅ {modulo}")
        except ImportError:
            print(f"❌ {modulo} no instalado")
            sys.exit(1)


def main():
    """Ejecuta la inicialización completa del proyecto."""
    print("="*60)
    print("INICIALIZADOR DE PROYECTO RNN - ANÁLISIS DE SENTIMIENTO")
    print("="*60)
    
    # Cambiar al directorio del script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # Ejecutar verificaciones e instalación
    verificar_python()
    instalar_dependencias()
    crear_directorios()
    validar_imports()
    
    print("\n" + "="*60)
    print("✅ INICIALIZACIÓN COMPLETADA")
    print("="*60)
    print("\n📚 Próximos pasos:")
    print("1. Descarga datos: python src/data/download_data.py --help")
    print("2. Preprocesa datos: python src/data/preprocess.py --help")
    print("3. Entrena modelo: python src/train.py --help")
    print("4. Evalúa modelo: python src/evaluate.py --help")
    print("\nVer README.md para instrucciones detalladas.")


if __name__ == "__main__":
    main()
