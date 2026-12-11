import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Configuración de la página
st.set_page_config(
    page_title="Predicción de Depresión Estudiantil",
    page_icon="🧠",
    layout="centered"
)

# Título y descripción
st.title("🧠 Asistente de Predicción de Depresión Estudiantil")
st.markdown("""
Esta aplicación utiliza un modelo de Machine Learning unificado (**Voting Classifier con SMOTE**)
para predecir la probabilidad de que un estudiante experimente depresión según factores demográficos,
académicos y económicos.
""")

# Cargar el pipeline unificado y el Label Encoder de la variable objetivo
@st.cache_resource
def cargar_modelo_y_recursos():
    # Cargamos el pipeline unificado que ya incluye imputador, escaladores, codificador y modelo final
    pipeline = joblib.load('modelo.joblib')
    label_encoder = joblib.load('label_encoder.joblib')
    return pipeline, label_encoder

try:
    pipeline, le = cargar_modelo_y_recursos()
    st.success("¡Modelo y preprocesadores cargados correctamente! 🚀")
except Exception as e:
    st.error(f"Error al cargar los artefactos del modelo: {e}")
    st.info("Asegúrate de tener todos los archivos .joblib en el directorio raíz de la app.")
    st.stop()

# Crear el formulario de entrada de datos
st.header("📝 Datos del Estudiante")

# Crear dos columnas para organizar el diseño del formulario
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Edad", min_value=15, max_value=80, value=22, step=1)
    cgpa = st.number_input("Promedio Académico (CGPA)", min_value=0.0, max_value=4.0, value=3.2, step=0.01)
    cost_without_study = st.number_input("Gastos mensuales fuera de estudios (Moneda Local)", min_value=1000, max_value=100000, value=15000, step=500)
    family_background = st.selectbox("Origen Familiar", ['Lower Middle class', 'Middle class', 'Rich class'])

with col2:
    relationship_status = st.selectbox("Estado de Relación", ['Single', 'In a Relationship', 'Complicated'])
    marital_status = st.selectbox("Estado Civil", ['Unmarried', 'Married', 'Separated'])
    friend_circle = st.selectbox("¿Tiene un buen círculo de amigos?", ['Yes', 'No'])
    home_division = st.selectbox("División de origen (Región)", ['Barisal', 'Chittagong', 'Dhaka', 'Khulna', 'Mymensingh', 'Rajshahi', 'Rangpur', 'Sylhet'])

# Botón de predicción
if st.button("🔮 Realizar Predicción", use_container_width=True):
    # Construir el DataFrame de entrada con los nombres de columna correctos usados en el entrenamiento
    input_data = pd.DataFrame([{
        'Age': age,
        'Family_background': family_background,
        'Relationship_status': relationship_status,
        'Marital_status': marital_status,
        'CGPA': cgpa,
        'friend_circle': friend_circle,
        'Cost_without_study': cost_without_study,
        'Home_division': home_division
    }])
    
    # Mostrar los datos de entrada para verificación
    st.write("### Datos ingresados enviados al Pipeline:")
    st.dataframe(input_data)
    
    try:
        # Realizar la predicción utilizando el pipeline unificado
        prediction_code = pipeline.predict(input_data)[0]
        prediction_probs = pipeline.predict_proba(input_data)[0]
        
        # Revertir la codificación para obtener el texto original ('Yes' o 'No')
        prediction_label = le.inverse_transform([prediction_code])[0]
        
        # Mostrar resultados de forma interactiva
        st.header("📊 Resultado del Diagnóstico")
        
        # Obtener el índice para la probabilidad de 'Yes'
        yes_idx = np.where(le.classes_ == 'Yes')[0][0]
        probabilidad_yes = prediction_probs[yes_idx] * 100
        
        if prediction_label == 'Yes':
            st.error(f"### 🚨 El modelo estima alta probabilidad de Depresión ({probabilidad_yes:.2f}%)")
            st.markdown("**Recomendación:** Considera buscar orientación académica, psicológica o conversar con tu círculo de apoyo cercano.")
        else:
            st.success(f"###  El modelo estima baja probabilidad de Depresión ({probabilidad_yes:.2f}%)")
            st.markdown("**Recomendación:** Mantén hábitos saludables y un buen equilibrio entre tus estudios y vida personal.")
            
    except Exception as e:
        st.error(f"Ocurrió un error al procesar la predicción: {e}")
