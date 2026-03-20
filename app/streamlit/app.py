from __future__ import annotations

import base64
import io
import os
import requests
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas


API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


st.set_page_config(page_title="MNIST Feedback Loop", layout="wide")
st.title("🧠 MNIST - Test, feedback et réentraînement")
st.caption("Dessine un chiffre, envoie-le au modèle, puis corrige-le si besoin.")

col1, col2 = st.columns([1.2, 1])

with col1:
    stroke_width = st.slider("Épaisseur du trait", 4, 24, 12)
    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 1)",
        stroke_width=stroke_width,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="mnist-canvas",
    )

with col2:
    st.subheader("Résultat")

    if canvas_result.image_data is not None:
        img = Image.fromarray(canvas_result.image_data.astype("uint8"), "RGBA")
        img = img.convert("L")
        img = img.resize((28, 28))
        st.image(img.resize((196, 196)), caption="Aperçu 28x28 agrandi")

        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        img_bytes = buffered.getvalue()

        if st.button("Prédire", use_container_width=True):
            files = {"file": ("canvas.png", img_bytes, "image/png")}
            response = requests.post(f"{API_BASE_URL}/predict", files=files, timeout=30)
            if response.ok:
                st.session_state["prediction"] = response.json()
            else:
                st.error(f"Erreur API: {response.text}")

        prediction = st.session_state.get("prediction")
        if prediction:
            st.success(f"Prédiction: **{prediction['predicted_label']}**")
            st.write(f"Confiance: **{prediction['confidence']:.2%}**")
            corrected = st.selectbox("Valeur correcte", list(range(10)), index=int(prediction["predicted_label"]))
            if st.button("Corriger", type="primary", use_container_width=True):
                payload = {
                    "predicted_label": int(prediction["predicted_label"]),
                    "corrected_label": int(corrected),
                    "confidence": float(prediction["confidence"]),
                    "image_base64": "data:image/png;base64," + base64.b64encode(img_bytes).decode("utf-8"),
                    "source": "streamlit-ui",
                    "metadata": {
                        "canvas_width": 280,
                        "canvas_height": 280,
                    },
                }
                response = requests.post(f"{API_BASE_URL}/correct", json=payload, timeout=30)
                if response.ok:
                    body = response.json()
                    st.success(f"Correction enregistrée (id={body['sample_id']})")
                else:
                    st.error(f"Erreur correction: {response.text}")
    else:
        st.info("Dessine un chiffre dans le canvas pour commencer.")

st.divider()
st.subheader("Résumé monitoring")
try:
    summary = requests.get(f"{API_BASE_URL}/metrics/summary", timeout=10).json()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Feedbacks", summary["total_feedback"])
    c2.metric("Erreurs", summary["total_errors"])
    c3.metric("Taux d'erreur", f"{summary['error_rate']:.1%}")
    c4.metric("Drift", f"{summary['drift_score']:.3f}")
    st.write("Réentraînement conseillé:", "Oui" if summary["retrain_recommended"] else "Non")
except Exception:
    st.warning("Impossible de charger le résumé de monitoring pour le moment.")
