import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

N_LAYERS, N_NEURONS = 2, 64
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
LABELS_ID = {  # nama Indonesia (tambahan, hanya tampilan)
    "apple": "Apel", "banana": "Pisang", "blackgram": "Kacang hitam", "chickpea": "Buncis/kabuli",
    "coconut": "Kelapa", "coffee": "Kopi", "cotton": "Kapas", "grapes": "Anggur", "jute": "Rami",
    "kidneybeans": "Kacang merah", "lentil": "Lentil", "maize": "Jagung", "mango": "Mangga",
    "mothbeans": "Kacang ngengat", "mungbean": "Kacang hijau", "muskmelon": "Blewah",
    "orange": "Jeruk", "papaya": "Pepaya", "pigeonpeas": "Kacang gude", "pomegranate": "Delima",
    "rice": "Padi", "watermelon": "Semangka",
}
# Rentang & nilai awal (dari statistik dataset); dipakai juga untuk peringatan di luar rentang
INPUTS = {
    "N":           dict(label="Nitrogen (N)",            min=0.0,  max=140.0, val=50.0,  step=1.0),
    "P":           dict(label="Fosfor (P)",              min=5.0,  max=145.0, val=53.0,  step=1.0),
    "K":           dict(label="Kalium (K)",              min=5.0,  max=205.0, val=48.0,  step=1.0),
    "temperature": dict(label="Suhu (°C)",               min=8.8,  max=43.7,  val=25.6,  step=0.1),
    "humidity":    dict(label="Kelembapan udara (%)",    min=14.3, max=100.0, val=71.5,  step=0.1),
    "ph":          dict(label="pH tanah",                min=3.5,  max=9.9,   val=6.5,   step=0.1),
    "rainfall":    dict(label="Curah hujan (mm)",        min=20.2, max=298.6, val=100.0, step=0.5),
}


def build_dnn(n_hidden_layers, n_neurons, n_in, n_out):
    layers, d = [], n_in
    for _ in range(n_hidden_layers):
        layers += [nn.Linear(d, n_neurons), nn.ReLU()]
        d = n_neurons
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


@st.cache_resource
def load_artifacts():
    scaler = joblib.load("results/scaler.pkl")
    le = joblib.load("results/label_encoder.pkl")
    model = build_dnn(N_LAYERS, N_NEURONS, len(FEATURES), len(le.classes_))
    model.load_state_dict(torch.load("results/model_dnn_final.pt", map_location="cpu"))
    model.eval()
    return model, scaler, le


def predict(model, scaler, le, values):
    x = scaler.transform(np.array([values], dtype="float32"))
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(x, dtype=torch.float32)), dim=1).numpy()[0]
    order = probs.argsort()[::-1]
    return [(le.classes_[i], float(probs[i])) for i in order]


def nama(c):
    return f"{LABELS_ID.get(c, c)} ({c})"


# ============================== Tampilan ==============================
st.set_page_config(page_title="Rekomendasi Tanaman DNN", page_icon="🌱", layout="wide")
st.title("🌱 Rekomendasi Jenis Tanaman")
st.caption("Model: Deep Neural Network (2 hidden layer × 64 neuron) • 7 parameter tanah & iklim • 22 jenis tanaman")

try:
    model, scaler, le = load_artifacts()
except Exception as e:
    st.error("File model belum ditemukan. Pastikan folder `results/` berisi "
             "`model_dnn_final.pt`, `scaler.pkl`, dan `label_encoder.pkl`.")
    st.exception(e)
    st.stop()

# Contoh data (opsional)
sample_df = pd.read_csv("Crop_recommendation.csv") if os.path.exists("Crop_recommendation.csv") else None

tab_pred, tab_info = st.tabs(["Prediksi", "Tentang model"])

with tab_pred:
    # Tombol contoh mengisi nilai input lewat session_state
    if sample_df is not None:
        if st.button("🎲 Isi dengan contoh acak dari dataset"):
            row = sample_df.sample(1).iloc[0]
            for f in FEATURES:
                st.session_state[f] = float(row[f])
            st.session_state["contoh_asli"] = row["label"]
            st.rerun()

    left, right = st.columns([1, 1.3], gap="large")
    with left:
        st.subheader("Masukkan kondisi lahan")
        for f in FEATURES:
            st.session_state.setdefault(f, INPUTS[f]["val"])
        values = []
        for f in FEATURES:
            c = INPUTS[f]
            values.append(st.number_input(
                c["label"], min_value=c["min"], max_value=c["max"],
                step=c["step"], key=f))
        go = st.button("🔍 Rekomendasikan", type="primary", width="stretch")

    with right:
        st.subheader("Hasil")
        if go or "contoh_asli" in st.session_state:
            hasil = predict(model, scaler, le, values)
            top, p_top = hasil[0]
            st.success(f"Rekomendasi utama: **{nama(top)}**  —  keyakinan model {p_top*100:.2f}%")
            if "contoh_asli" in st.session_state:
                st.info(f"Label asli contoh dari dataset: **{nama(st.session_state['contoh_asli'])}**. "
                        "Catatan: contoh acak bisa berasal dari data latih.")
            if p_top < 0.60:
                st.warning("Keyakinan model rendah: kondisi ini mirip beberapa tanaman. "
                           "Pertimbangkan alternatif di bawah.")
            top3 = pd.DataFrame(hasil[:3], columns=["Tanaman", "Probabilitas"])
            top3["Tanaman"] = top3["Tanaman"].map(nama)
            st.markdown("**3 kandidat teratas**")
            st.bar_chart(top3.set_index("Tanaman")["Probabilitas"], horizontal=True)
            with st.expander("Probabilitas semua 22 tanaman"):
                allp = pd.DataFrame(hasil, columns=["Tanaman", "Probabilitas"])
                allp["Tanaman"] = allp["Tanaman"].map(nama)
                allp["Probabilitas (%)"] = (allp["Probabilitas"] * 100).round(2)
                st.dataframe(allp[["Tanaman", "Probabilitas (%)"]], hide_index=True, width="stretch")
        else:
            st.info("Isi nilai di kiri lalu klik **Rekomendasikan**.")

        # Peringatan nilai di luar rentang data latih
        out = [INPUTS[f]["label"] for f, v in zip(FEATURES, values)
               if v < INPUTS[f]["min"] or v > INPUTS[f]["max"]]
        if out:
            st.warning("Di luar rentang data latih: " + ", ".join(out) + ". Hasil kurang bisa dipercaya.")

with tab_info:
    st.markdown("""
**Cara kerja:** 7 masukan → distandardisasi (`StandardScaler` dari data latih) → DNN → Softmax → tanaman dengan probabilitas tertinggi.

**Performa (data uji 440 sampel, rata-rata 5 seed):** accuracy 98,55% ± 0,67.

**Batasan yang perlu diketahui**
- Probabilitas adalah *keyakinan model*, bukan jaminan tanaman akan tumbuh baik.
- Model hanya mengenal 22 tanaman dan nilai dalam rentang data latih.
- Data berasal dari satu dataset publik (Crop Recommendation); belum diuji di lapangan.
- Faktor lain (jenis tanah, hama, harga pasar, musim tanam) tidak dipertimbangkan.
""")
