import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd
from PIL import Image
import os

st.set_page_config(page_title="Detector de Roturas", layout="wide")

st.title("Detector de Roturas - Moleos")
st.write("Carga una imagen para detectar roturas en el moleo")

# Cargar el modelo
@st.cache_resource
def cargar_modelo():
    modelo_path = "mejor_modelo_fase1.keras"  
    if os.path.exists(modelo_path):
        modelo = keras.models.load_model(modelo_path)
        return modelo
    else:
        st.error(f"Modelo no encontrado en {modelo_path}")
        return None

modelo = cargar_modelo()

if modelo is not None:
    # Cargar imagen
    archivo_imagen = st.file_uploader("Selecciona una imagen", type=["jpg", "jpeg", "png"])
    
    if archivo_imagen is not None:
        imagen = Image.open(archivo_imagen)
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Imagen Original")
            st.image(imagen, use_column_width=True)
        
        # Procesar imagen
        input_shape = modelo.input_shape  # e.g., (None, 224, 224, 1) o (None, 224, 224, 3)
        _, target_h, target_w, target_c = input_shape

        if target_c == 1:
            imagen_proc = imagen.convert('L')  # escala de grises
        else:
            imagen_proc = imagen.convert('RGB')

        img_array = np.array(imagen_proc.resize((target_h, target_w)), dtype=np.float32) / 255.0

        if target_c == 1:
            img_array = np.expand_dims(img_array, axis=-1)

        img_array = np.expand_dims(img_array, axis=0)

        # Predicción
        prediccion = modelo.predict(img_array, verbose=0)
        porcentaje_rotura = float(prediccion[0][0] * 100)
        
        with col2:
            st.subheader("Resultado")
            st.metric("Porcentaje de Rotura", f"{porcentaje_rotura:.2f}%")
            
            # Indicador visual
            color = "🔴" if porcentaje_rotura > 50 else "🟡" if porcentaje_rotura > 25 else "🟢"
            st.write(f"{color} {'ROTURA DETECTADA' if porcentaje_rotura > 50 else 'POSIBLE ROTURA' if porcentaje_rotura > 25 else 'SIN ROTURA'}")

            # Gráfico de porcentaje
            import altair as alt
            st.subheader("Visualización")
            datos = {
                "Estado": ["Rotura", "Sin rotura"],
                "Porcentaje": [porcentaje_rotura, 100 - porcentaje_rotura],
                "Color": ["rotura", "sin_rotura"],
            }
            df = pd.DataFrame(datos)
            grafico = alt.Chart(df).mark_bar().encode(
                x=alt.X("Estado:N", title="Estado"),
                y=alt.Y("Porcentaje:Q", title="Porcentaje (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("Color:N", scale=alt.Scale(domain=["rotura", "sin_rotura"], range=["#d62728", "#2ca02c"]), legend=None),
            ).properties(width=300, height=250)
            st.altair_chart(grafico, use_container_width=True)
            st.write("\n")
            st.write("- Rojo: probabilidad de rotura\n- Verde: probabilidad de no rotura")
else:
    st.error("Por favor, coloca tu modelo Keras en la carpeta del proyecto")