import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

# =========================================================
# KONFIGURASI
# =========================================================
MODEL_PATH = "best_model.h5"
IMG_SIZE = (32, 32)  # sesuai input_shape model (CIFAR-10)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

st.set_page_config(page_title="Klasifikasi Gambar CIFAR-10", page_icon="🖼️", layout="centered")

# =========================================================
# LOAD MODEL (di-cache biar tidak reload tiap interaksi)
# =========================================================
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

def preprocess_image(image: Image.Image):
    # pastikan gambar RGB (buang alpha channel kalau ada, atau ubah grayscale ke RGB)
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)
    img_array = np.array(image) / 255.0  # normalisasi sesuai training
    img_array = np.expand_dims(img_array, axis=0)  # tambah dimensi batch
    return img_array

# =========================================================
# UI
# =========================================================
st.title("🖼️ Klasifikasi Gambar CNN — CIFAR-10")
st.write(
    "Upload sebuah gambar, dan model CNN (ResNet50 transfer learning, "
    "hasil hyperparameter tuning) akan memprediksi kategorinya."
)
st.caption(
    "Kategori yang bisa dikenali: " + ", ".join(CLASS_NAMES) +
    ". Catatan: model dilatih pada gambar kecil 32x32 piksel, "
    "jadi gambar yang diupload akan otomatis diperkecil sebelum diprediksi."
)

uploaded_file = st.file_uploader("Pilih gambar (jpg/png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Gambar yang diupload", use_container_width=True)

    try:
        model = load_model()
    except Exception as e:
        st.error(f"Gagal memuat model dari '{MODEL_PATH}'. Pastikan file model ada di folder yang sama. Error: {e}")
        st.stop()

    with st.spinner("Memproses prediksi..."):
        processed = preprocess_image(image)
        predictions = model.predict(processed)[0]

    top_idx = int(np.argmax(predictions))
    top_class = CLASS_NAMES[top_idx]
    top_conf = float(predictions[top_idx]) * 100

    st.subheader("Hasil Prediksi")
    st.success(f"**{top_class.upper()}** (keyakinan: {top_conf:.2f}%)")

    st.write("Probabilitas seluruh kelas:")
    prob_dict = {CLASS_NAMES[i]: float(predictions[i]) for i in range(len(CLASS_NAMES))}
    prob_dict_sorted = dict(sorted(prob_dict.items(), key=lambda x: x[1], reverse=True))
    st.bar_chart(prob_dict_sorted)

else:
    st.info("Silakan upload gambar terlebih dahulu untuk memulai prediksi.")
