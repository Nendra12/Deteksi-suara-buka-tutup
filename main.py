import streamlit as st
import numpy as np
import pandas as pd
import librosa
import pickle
import tempfile

model = pickle.load(open("model/model_knn_buka_tutup.pkl", "rb"))
scaler = pickle.load(open("model/scaler_buka_tutup.pkl", "rb"))

def extract_features(y, sr):
    mean = np.mean(y)
    std = np.std(y)
    rms = np.mean(librosa.feature.rms(y=y))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    return {
        "mean": mean,
        "std": std,
        "rms": rms,
        "zcr": zcr,
        "centroid": centroid,
        "bandwidth": bandwidth,
        "contrast": contrast,
        "rolloff": rolloff
    }

def predict_audio(file_path):
    sr = 16000
    y, _ = librosa.load(file_path, sr=sr)
    y_trimmed, _ = librosa.effects.trim(y, top_db=20)
    y_norm = y_trimmed / np.max(np.abs(y_trimmed))
    
    feat = extract_features(y_norm, sr)
    feat_df = pd.DataFrame([feat])
    feat_scaled = scaler.transform(feat_df)
    
    pred = model.predict(feat_scaled)[0]
    prob = model.predict_proba(feat_scaled)[0]
    classes = model.classes_
    
    return pred, dict(zip(classes, prob))

st.set_page_config(page_title="Deteksi Suara Buka/Tutup", page_icon="🎙️", layout="centered")
st.title("Deteksi Suara 'Buka' atau 'Tutup'")

st.write("Aplikasi ini dapat mendeteksi apakah suara yang diinput merupakan perintah **'buka'** atau **'tutup'**.")
st.divider()

# option = st.radio("Pilih metode input:", ["Upload File", "Rekam Suara"])

# if option == "Upload File":
uploaded_file = st.file_uploader("Upload file .wav", type=["wav"])
if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name
    
    st.audio(uploaded_file, format='audio/wav')

    if st.button("🔍 Deteksi"):
        with st.spinner("Sedang memproses..."):
            pred, prob = predict_audio(tmp_path)
            st.success(f"Hasil Klasifikasi: **{pred.upper()}**")
            st.write("Probabilitas:")
            for cls, p in prob.items():
                st.progress(float(p))
                st.write(f"{cls}: {p*100:.2f}%")