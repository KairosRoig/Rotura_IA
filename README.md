# Detector de Roturas - Moleos

Proyecto Streamlit para detectar roturas en imágenes de moleos usando un modelo Keras.

## Estructura del proyecto

- `main.py` - App principal de Streamlit.
- `mejor_modelo_fase1.keras` - Modelo pre-entrenado.
- `dependencias/requirements.txt` - dependencias Python.

## Requisitos

- Python 3.9+
- Virtualenv (recomendado)

## Instalación y ejecución

1. Abre PowerShell en `C:\Users\Usuario\Desktop\Rotura_IA`
2. Crea/activa el entorno virtual:
   - `python -m venv venv`
   - `venv\Scripts\activate`
3. Instala dependencias:
   - `pip install -r dependencias/requirements.txt`
   - Si usas `altair` y `pandas`, agregar:
     - `pip install altair pandas`
4. Ejecuta la app:
   - `streamlit run main.py`
5. Se abrirá en el navegador y podrás cargar una imagen.

## Uso

- Carga una imagen `jpg`, `jpeg` o `png`.
- El sistema muestra: imagen original, porcentaje de rotura, estado y gráfico de barras.

## Notas

- Si tu modelo espera 1 canal (escala de grises), la app lo convierte automáticamente.
- Si tu modelo espera 3 canales, la app usa RGB.
- En Windows, TensorFlow 2.11+ no usa GPU nativa. Usa WSL2/DirectML si necesitas GPU.
