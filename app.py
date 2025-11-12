import io
import os
from typing import Tuple

# Environment stability tweaks for macOS / BLAS backends
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from PIL import Image
import streamlit as st

# -----------------------------------------------------------------------------
# Page config and basic theming
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Skin Cancer Detection",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
/* Global font and background tweaks */
html, body, [class*="css"]  {
  font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen,
               Ubuntu, Cantarell, "Fira Sans", "Droid Sans", "Helvetica Neue", sans-serif;
}

/* Nice card shadow */
.block-container {
  padding-top: 2rem !important;
}

.stApp {
  background: linear-gradient(135deg, #0f172a 0%, #1f2937 100%);
  color: #e5e7eb;
}

/* Title gradient */
.h1-title span {
  background: linear-gradient(90deg, #38bdf8 0%, #34d399 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}

/* Result badge */
.result-badge {
  display: inline-block;
  padding: 0.6rem 1rem;
  border-radius: 999px;
  font-weight: 600;
}
.result-badge.benign { background: #10b98122; color: #10b981; border: 1px solid #10b98155; }
.result-badge.malignant { background: #ef444422; color: #ef4444; border: 1px solid #ef444455; }

/* Upload dropzone accent */
[data-testid="stFileUploader"] > div {
  border: 1px dashed #94a3b8 !important;
  background: #0b1220;
}

/* Subtle cards */
.card {
  border-radius: 16px;
  padding: 1rem 1.25rem;
  background: #0b1220;
  border: 1px solid #1f2937;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Constants aligned with training notebook
# -----------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "skin_cancer_model.h5")
IMG_SIZE: Tuple[int, int] = (224, 224)
CLASS_NAMES = {0: "Benign", 1: "Malignant"}

# -----------------------------------------------------------------------------
# Utilities: model loading and preprocessing
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=True)
def load_skin_cancer_model():
    """Lazy-import TensorFlow/Keras to avoid startup crashes in some environments."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")

    try:
        import tensorflow as tf
        from tensorflow.keras.models import load_model
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass
        model = load_model(MODEL_PATH, compile=False)
        return model
    except Exception as e:
        st.error(
            "Model yüklenirken hata oluştu. Ortam bağımlılıkları ile ilgili bir uyumsuzluk olabilir.\n"
            f"Detay: {e}"
        )
        raise


def preprocess_image(file: bytes) -> np.ndarray:
    """Load image bytes, resize to 224x224, scale to [0,1], expand dims.
    Returns array of shape (1, 224, 224, 3).
    """
    img = Image.open(io.BytesIO(file)).convert("RGB")
    img = img.resize(IMG_SIZE, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def predict(model, arr: np.ndarray) -> Tuple[float, int]:
    """Run inference and return (prob_malignant, predicted_label)."""
    pred = model.predict(arr, verbose=0)
    if isinstance(pred, (list, tuple)):
        pred = pred[0]
    prob = float(np.squeeze(pred))
    prob = float(np.clip(prob, 0.0, 1.0))
    label = 1 if prob >= 0.5 else 0
    return prob, label


# -----------------------------------------------------------------------------
# UI
# -----------------------------------------------------------------------------
st.markdown('<h1 class="h1-title"><span>Skin Cancer Detection</span> 🩺</h1>', unsafe_allow_html=True)
st.caption("Yüklediğiniz deri görüntüsünün Malignant (kanser) veya Benign (kanser değil) olup olmadığını tahmin eder.")

with st.sidebar:
    st.subheader("Model Bilgisi")
    st.write("• Girdi boyutu: 224×224 RGB")
    st.write("• Normalizasyon: piksel/255")
    st.write("• Çıkış: sigmoid (ikili sınıflandırma)")
    st.write("• Sınıf eşlemeleri: Benign → 0, Malignant → 1")
    threshold = st.slider("Karar eşiği (Malignant)", 0.1, 0.9, 0.5, 0.01)

st.divider()

uploaded = st.file_uploader(
    "Bir cilt görüntüsü yükleyin", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=False
)

if uploaded:
    cols = st.columns([1, 1])
    with cols[0]:
        st.markdown("### Önizleme")
        st.image(uploaded, caption=uploaded.name, use_container_width=True)

    with cols[1]:
        st.markdown("### Tahmin")
        with st.spinner("Model yükleniyor ve görüntü hazırlanıyor..."):
            model = load_skin_cancer_model()
            arr = preprocess_image(uploaded.getvalue())
        prob, label = predict(model, arr)

        final_label = 1 if prob >= threshold else 0
        label_name = CLASS_NAMES[final_label]

        badge_class = "malignant" if final_label == 1 else "benign"
        st.markdown(f"<span class='result-badge {badge_class}'>Sonuç: {label_name}</span>", unsafe_allow_html=True)

        st.progress(prob if prob <= 1 else 1)
        st.metric(label="Malignant Olasılığı", value=f"{prob*100:.2f}%")

        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            if final_label == 1:
                st.write("⚠️ Bu görüntü 'Malignant' olarak sınıflandırıldı. Lütfen bir sağlık profesyoneline danışın.")
            else:
                st.write("✅ Bu görüntü 'Benign' olarak sınıflandırıldı. Yine de klinik değerlendirme en doğrusudur.")
            st.write("Not: Bu sonuç bir tıbbi teşhis değildir. Model performansı veri ve eğitim koşullarına bağlıdır.")
            st.markdown("</div>", unsafe_allow_html=True)

else:
    st.info("Soldaki yandan eşik değerini ayarlayabilir, bir görüntü yükledikten sonra tahmini görebilirsiniz.")

st.divider()
st.caption(
    "Model: skin_cancer_model.h5 • Eğitimde kullanılan etiketler: Benign=0, Malignant=1 • "
    "Kaynak: ./data/ dizini."
)