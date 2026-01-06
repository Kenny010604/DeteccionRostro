import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os

# ---------------- CONFIGURACIÓN GENERAL ----------------
st.set_page_config(
    page_title="Detección de Rostros",
    page_icon="🙂",
    layout="wide"
)

# ---------------- ESTILOS CSS (CLARO) ----------------
st.markdown("""
<style>
.main {
    background-color: #eef2f7;
}
.title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #1f3c88;
    margin-bottom: 8px;
}
.subtitle {
    text-align: center;
    color: #4a4a4a;
    margin-bottom: 40px;
    font-size: 18px;
}
.card {
    background-color: #ffffff;
    padding: 28px;
    border-radius: 18px;
    box-shadow: 0px 10px 25px rgba(0,0,0,0.10);
}
h3 {
    color: #1f3c88;
}
.footer {
    text-align: center;
    color: #555555;
    margin-top: 40px;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- TÍTULO ----------------
st.markdown("<div class='title'>🙂 Detección de Rostros</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>OpenCV + Streamlit · Visión por Computador</div>", unsafe_allow_html=True)

# ---------------- CARGA DEL CLASIFICADOR ----------------
cascade_path = "haarcascade_frontalface_default.xml"

if not os.path.exists(cascade_path):
    st.error("❌ No se encontró el archivo haarcascade_frontalface_default.xml")
    st.stop()

face_cascade = cv2.CascadeClassifier(cascade_path)

# ---------------- FUNCIÓN DE DETECCIÓN ----------------
def detect_faces(image: Image.Image):
    img = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 102, 204), 3)

    return Image.fromarray(img), len(faces)

# ---------------- LAYOUT PRINCIPAL ----------------
col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📂 Subir imagen")
    uploaded_file = st.file_uploader(
        "Selecciona una imagen",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        result_img, count = detect_faces(image)
        st.image(result_img, caption=f"Rostros detectados: {count}", use_column_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📸 Cámara en tiempo real")
    camera_image = st.camera_input(
        "Toma una foto",
        label_visibility="collapsed"
    )

    if camera_image:
        image = Image.open(camera_image)
        result_img, count = detect_faces(image)
        st.image(result_img, caption=f"Rostros detectados: {count}", use_column_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown("""
<div class='footer'>
Proyecto académico · Detección de Rostros con OpenCV<br>
Python · Streamlit · Visión Artificial
</div>
""", unsafe_allow_html=True)
