import json
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

N_LAYERS, N_NEURONS = 2, 64
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
FIELDS = {  # label, satuan, min, max, nilai awal, langkah, bantuan
    "N":           ("N Nitrogen",      "mg/kg", 0.0,   140.0, 50.0,  1.0, "Kandungan nitrogen tanah. Rentang data latih: 0–140."),
    "P":           ("P Fosfor",        "mg/kg", 5.0,   145.0, 53.0,  1.0, "Kandungan fosfor tanah. Rentang data latih: 5–145."),
    "K":           ("K Kalium",        "mg/kg", 5.0,   205.0, 48.0,  1.0, "Kandungan kalium tanah. Rentang data latih: 5–205."),
    "temperature": ("Suhu",           "°C",    8.8,   43.7,  25.6,  0.1, "Suhu rata-rata. Rentang data latih: 8,8–43,7."),
    "humidity":    ("Kelembapan",     "%",     14.3,  100.0, 71.5,  0.1, "Kelembapan udara relatif. Rentang data latih: 14,3–100."),
    "ph":          ("pH tanah",       "",      3.5,   9.9,   6.5,   0.1, "Keasaman tanah. Rentang data latih: 3,5–9,9."),
    "rainfall":    ("Hujan",          "mm",    20.2,  298.6, 100.0, 0.5, "Curah hujan. Rentang data latih: 20–299."),
}
NAMA_ID = {
    "apple": "Apel", "banana": "Pisang", "blackgram": "Kacang hitam", "chickpea": "Buncis kabuli",
    "coconut": "Kelapa", "coffee": "Kopi", "cotton": "Kapas", "grapes": "Anggur", "jute": "Rami",
    "kidneybeans": "Kacang merah", "lentil": "Lentil", "maize": "Jagung", "mango": "Mangga",
    "mothbeans": "Kacang ngengat", "mungbean": "Kacang hijau", "muskmelon": "Blewah",
    "orange": "Jeruk", "papaya": "Pepaya", "pigeonpeas": "Kacang gude", "pomegranate": "Delima",
    "rice": "Padi", "watermelon": "Semangka",
}


def nama(c):
    return f"{NAMA_ID.get(c, c)} ({c})"


# ============================ Model ============================
def build_dnn(n_hidden_layers, n_neurons, n_in, n_out):
    layers, d = [], n_in
    for _ in range(n_hidden_layers):
        layers += [nn.Linear(d, n_neurons), nn.ReLU()]
        d = n_neurons
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


@st.cache_resource
def load_models():
    scaler = joblib.load("results/scaler.pkl")
    le = joblib.load("results/label_encoder.pkl")
    dnn = build_dnn(N_LAYERS, N_NEURONS, len(FEATURES), len(le.classes_))
    dnn.load_state_dict(torch.load("results/model_dnn_final.pt", map_location="cpu"))
    dnn.eval()
    svm = None
    for path in ("results/model_svm_final.pkl", "results/svm_model.pkl"):  # nama dari notebook, lalu nama alternatif
        if os.path.exists(path):
            svm = joblib.load(path)
            break
    return dnn, scaler, le, svm


@st.cache_data
def load_samples(_le):
    """Contoh dari DATA UJI (aman). Jika tidak ada, dari CSV (bisa data latih)."""
    if os.path.exists("results/split_data.npz"):
        d = np.load("results/split_data.npz", allow_pickle=False)
        return d["X_test_raw"], d["y_test"], "uji"
    if os.path.exists("Crop_recommendation.csv"):
        df = pd.read_csv("Crop_recommendation.csv")
        return df[FEATURES].values, _le.transform(df["label"]), "semua"
    return None, None, None


@st.cache_data
def load_metrics():
    if os.path.exists("results/metrics.json"):
        with open("results/metrics.json", encoding="utf-8") as f:
            return json.load(f)
    return None


def predict_dnn(dnn, scaler, le, values):
    x = scaler.transform(np.array([values], dtype="float32"))
    with torch.no_grad():
        p = torch.softmax(dnn(torch.tensor(x, dtype=torch.float32)), dim=1).numpy()[0]
    o = p.argsort()[::-1]
    return [(le.classes_[i], float(p[i])) for i in o]


def predict_svm(svm, le, values):
    """Mengembalikan (label, probabilitas atau None)."""
    x = np.array([values])
    if hasattr(svm, "predict_proba"):
        try:
            p = svm.predict_proba(x)[0]
            i = int(p.argmax())
            return le.classes_[i], float(p[i])
        except Exception:
            pass
    return le.inverse_transform(svm.predict(x))[0], None


# ============================ State ============================
def defaults():
    for f in FEATURES:
        st.session_state[f] = FIELDS[f][4]


for f in FEATURES:
    st.session_state.setdefault(f, FIELDS[f][4])
st.session_state.setdefault("run", False)


def fill_sample():
    X, y, _ = load_samples(le)
    if X is None:
        return
    i = int(np.random.randint(len(X)))
    vals = []
    for f, v in zip(FEATURES, X[i]):
        lo, hi = FIELDS[f][2], FIELDS[f][3]
        v = float(np.clip(v, lo, hi))
        st.session_state[f] = v
        vals.append(v)
    st.session_state["sample"] = (vals, le.classes_[int(y[i])])
    st.session_state["run"] = True


def reset_all():
    defaults()
    st.session_state["run"] = False
    st.session_state.pop("sample", None)


# ============================ Data pendukung tampilan ============================
@st.cache_data
def read_csv_safe(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def acc_text(df, prefix):
    if df is None:
        return None
    r = df[df["Model"].astype(str).str.startswith(prefix)]
    return str(r.iloc[0]["Accuracy"]) if len(r) else None


# ============================ Tampilan ============================
st.set_page_config(page_title="Rekomendasi Tanaman", page_icon="🌱", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""
<style>
  /* Layout & Tombol */
  .block-container {
    padding-top: 1.6rem;
    max-width: 1100px;
  }
  header[data-testid="stHeader"] {
    background: transparent;
  }
  [data-testid="stSidebar"] {
    min-width: 22rem;
  }
  button[data-testid^="stBaseButton-primary"] {
    background: #2e7d32 !important;
    border-color: #2e7d32 !important;
    color: #fff !important;
    font-weight: 700;
  }
  button[data-testid^="stBaseButton-primary"]:hover {
    background: #1b5e20 !important;
    border-color: #1b5e20 !important;
  }

  /* Tipografi & Chips */
  .ttl {
    font-size: 2.1rem;
    font-weight: 800;
    line-height: 1.25;
    margin: 0 0 .15rem 0;
  }
  .sub {
    opacity: .8;
    line-height: 1.4;
    margin: 0 0 .7rem 0;
  }
  .sec {
    font-size: 1.1rem;
    font-weight: 800;
    margin: 1.1rem 0 .4rem 0;
  }
  .muted {
    opacity: .78;
    font-size: .92rem;
    margin: 0;
  }
  .chips {
    display: flex;
    flex-wrap: wrap;
    gap: .45rem;
    margin-bottom: 1rem;
  }
  .chip {
    border: 1px solid rgba(128, 128, 128, .4);
    border-radius: 8px;
    padding: .15rem .6rem;
    font-size: .85rem;
    background: var(--secondary-background-color);
  }

  /* Kartu & Hasil Prediksi */
  .card {
    background: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, .28);
    border-radius: 14px;
    padding: 1rem 1.25rem;
    height: 100%;
  }
  .howto {
    min-height: 7rem;
  }
  .result {
    background: rgba(46, 125, 50, .13);
    border: 1.5px solid rgba(46, 125, 50, .55);
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
  }
  .result .lbl {
    font-size: .92rem;
    opacity: .8;
    margin: 0;
  }
  .result .big {
    font-size: 2.3rem;
    font-weight: 800;
    line-height: 1.15;
    margin: .15rem 0 0 0;
  }
  .result .eng {
    font-size: 1rem;
    opacity: .7;
    margin: 0 0 .6rem 0;
  }

  /* Badge & Tag Model */
  .badge {
    display: inline-block;
    padding: .18rem .75rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: .9rem;
    color: #fff;
  }
  .b-hi  { background: #1b7a2f; }
  .b-mid { background: #a06a00; }
  .b-lo  { background: #c62828; }
  .b-na  { background: #546e7a; }
  .tag {
    float: right;
    font-size: .78rem;
    font-weight: 700;
    border: 1px solid currentColor;
    border-radius: 6px;
    padding: .05rem .45rem;
    opacity: .85;
  }
  .mname {
    font-size: .9rem;
    font-weight: 700;
    margin: 0;
    opacity: .85;
  }
  .mres {
    font-size: 1.3rem;
    font-weight: 800;
    margin: .25rem 0;
  }

  /* Daftar Peringkat */
  .rk-row {
    display: flex;
    align-items: center;
    gap: .8rem;
    padding: .45rem .3rem;
    border-radius: 8px;
  }
  .rk-row.first {
    background: rgba(46, 125, 50, .14);
  }
  .rk-n {
    width: 1.6rem;
    font-weight: 800;
    opacity: .7;
  }
  .rk-name {
    width: 12.5rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    font-weight: 600;
  }
  .rk-name small {
    opacity: .65;
    font-weight: 400;
  }
  .rk-track {
    flex: 1;
    height: 12px;
    background: rgba(128, 128, 128, .25);
    border-radius: 8px;
    overflow: hidden;
  }
  .rk-fill {
    height: 100%;
    background: #2e7d32;
    border-radius: 8px;
  }
  .rk-val {
    width: 3.8rem;
    text-align: right;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
  }
</style>
""", unsafe_allow_html=True)

try:
    dnn, scaler, le, svm = load_models()
except Exception as e:
    st.error("File model belum lengkap. Folder `results/` harus berisi `model_dnn_final.pt`, "
             "`scaler.pkl`, dan `label_encoder.pkl`.")
    st.exception(e)
    st.stop()

df_cmp = read_csv_safe("results/perbandingan_dnn_svm.csv")
n_param = sum(p.numel() for p in dnn.parameters())
svm_desc = "SVM"
if svm is not None:
    try:
        sp_ = svm.named_steps["svc"].get_params()
        svm_desc = f"SVM (kernel {sp_['kernel']}, C={sp_['C']:g})"
    except Exception:
        pass

# ---------- Sidebar: hanya input ----------
with st.sidebar:
    st.markdown("### Parameter Tanah & Iklim")
    c1, c2 = st.columns(2)
    c1.button("🎲 Contoh", on_click=fill_sample, width="stretch",
              help="Isi otomatis dengan satu data acak dari DATA UJI (belum pernah dilihat model).")
    c2.button("↺ Reset", on_click=reset_all, width="stretch", help="Kembalikan ke nilai awal.")

    def num(f):
        lab, unit, lo, hi, _, step, hlp = FIELDS[f]
        return st.number_input(f"{lab} ({unit})" if unit else lab, min_value=lo, max_value=hi,
                               step=step, key=f, help=hlp)

    with st.form("input_form", border=False):
        with st.expander("Nutrisi makro (NPK)", expanded=True):
            n = num("N"); p = num("P"); k = num("K")
        with st.expander("Kondisi lingkungan & tanah", expanded=True):
            a, b = st.columns(2)
            with a: t = num("temperature")
            with b: h = num("humidity")
            a, b = st.columns(2)
            with a: ph = num("ph")
            with b: r = num("rainfall")
        submitted = st.form_submit_button("🔍 Analisis & rekomendasikan", type="primary", width="stretch")
    st.caption("Isi nilai, lalu klik tombol hijau. Nilai di luar rentang data latih akan diberi peringatan.")

if submitted:
    st.session_state["run"] = True
values = [n, p, k, t, h, ph, r]

# ---------- Header ----------
st.markdown('<div class="ttl">🌱 Rekomendasi Jenis Tanaman</div>'
            '<div class="sub">Klasifikasi 22 jenis tanaman dengan Deep Neural Network dari 7 parameter tanah dan iklim.</div>',
            unsafe_allow_html=True)
chips = [f"Dataset: AgriSens (2.200 data, 22 kelas)", f"Model utama: DNN 2×64 ({n_param:,} parameter)".replace(",", ".")]
if svm is not None:
    chips.append(f"Pembanding: {svm_desc}")
st.markdown('<div class="chips">' + "".join(f'<span class="chip">{c}</span>' for c in chips) + "</div>",
            unsafe_allow_html=True)

if not st.session_state["run"]:
    a, b, c = st.columns(3)
    a.markdown('<div class="card howto"><p class="mname">1 · Isi data di panel kiri</p><p class="muted">Ketik 7 nilai, '
               'atau klik <b>Contoh</b> untuk contoh dari data uji.</p></div>', unsafe_allow_html=True)
    b.markdown('<div class="card howto"><p class="mname">2 · Klik tombol hijau</p><p class="muted">'
               '<b>Analisis &amp; rekomendasikan</b> menjalankan model.</p></div>', unsafe_allow_html=True)
    c.markdown('<div class="card howto"><p class="mname">3 · Baca hasilnya</p><p class="muted">Tanaman utama, '
               'tingkat keyakinan, dan perbandingan dengan SVM muncul di sini.</p></div>', unsafe_allow_html=True)
    st.stop()

out = [FIELDS[f][0] for f, v in zip(FEATURES, values) if v < FIELDS[f][2] or v > FIELDS[f][3]]
if out:
    st.warning("Nilai di luar rentang data latih: " + ", ".join(out) + ". Hasil kurang dapat dipercaya.")

# ---------- Pilihan tampilan (satu kontrol saja) ----------
if svm is not None:
    view = st.radio("Tampilkan hasil dari", ["Bandingkan DNN & SVM", "DNN saja", "SVM saja"],
                    horizontal=True, key="view",
                    captions=[None, f"Akurasi uji {acc_text(df_cmp, 'DNN (rata-rata') or '-'}%",
                              f"Akurasi uji {acc_text(df_cmp, 'SVM') or '-'}%"])
else:
    view = "DNN saja"
    st.caption("Perbandingan SVM belum aktif: letakkan `results/model_svm_final.pkl` di folder results.")

res = predict_dnn(dnn, scaler, le, values)
top, ptop = res[0]
if ptop >= 0.90:
    cls, lvl = "b-hi", "✅ Keyakinan tinggi"
elif ptop >= 0.60:
    cls, lvl = "b-mid", "⚠️ Keyakinan sedang"
else:
    cls, lvl = "b-lo", "❗ Keyakinan rendah"
s_lab, s_p = predict_svm(svm, le, values) if svm is not None else (None, None)


def hero(title, crop, badge, note):
    st.markdown(f"""<div class="result">
  <span class="tag">{'MODEL UTAMA' if 'DNN' in title else 'PEMBANDING'}</span>
  <p class="lbl">Rekomendasi · {title}</p>
  <p class="big">{NAMA_ID.get(crop, crop)}</p>
  <p class="eng">{crop}</p>
  {badge}
  <p class="muted" style="margin-top:.7rem">{note}</p></div>""", unsafe_allow_html=True)


runner, prunner = res[1]
note_dnn = (f"Kandidat terdekat: {nama(runner)} ({prunner*100:.1f}%)." if prunner >= 0.15
            else "Tidak ada kandidat lain yang mendekati.")
badge_dnn = f'<span class="badge {cls}">{lvl} · {ptop*100:.1f}%</span>'

if view == "SVM saja":
    sp = (f'<span class="badge b-na">Probabilitas {s_p*100:.1f}%</span>' if s_p is not None
          else '<span class="badge b-na">Probabilitas tidak tersedia untuk SVM ini</span>')
    hero("SVM", s_lab, sp, "SVM hanya memberi satu jawaban. Pilih \"DNN saja\" untuk melihat peringkat probabilitas.")
elif view == "DNN saja":
    hero("DNN", top, badge_dnn, note_dnn)
else:
    c1, c2 = st.columns(2)
    c1.markdown(f'<div class="card"><span class="tag">MODEL UTAMA</span><p class="mname">DEEP NEURAL NETWORK</p>'
                f'<p class="mres">{nama(top)}</p>{badge_dnn}</div>', unsafe_allow_html=True)
    sp = f"Probabilitas {s_p*100:.1f}%" if s_p is not None else "Probabilitas tidak tersedia"
    c2.markdown(f'<div class="card"><span class="tag">PEMBANDING</span><p class="mname">SUPPORT VECTOR MACHINE</p>'
                f'<p class="mres">{nama(s_lab)}</p><span class="badge b-na">{sp}</span></div>', unsafe_allow_html=True)
    st.write("")
    if s_lab == top:
        st.success("Kedua model sepakat pada tanaman yang sama. Hasil ini lebih bisa dipercaya.")
    else:
        st.warning("Kedua model berbeda pendapat. Periksa kembali data masukan dan pertimbangkan kandidat lain di bawah.")

st.caption("Keyakinan adalah angka dari model, bukan jaminan tanaman akan tumbuh atau panen baik.")

smp = st.session_state.get("sample")
if smp and np.allclose(smp[0], values, atol=1e-6):
    benar = smp[1] == top
    (st.success if benar else st.error)(
        f"Label asli sampel ini (data uji): **{nama(smp[1])}** → prediksi DNN {'benar ✅' if benar else 'salah ❌'}.")

# ---------- Peringkat (satu komponen: bar + persen, tanpa tabel ganda) ----------
if view != "SVM saja":
    st.markdown('<div class="sec">5 kandidat teratas (probabilitas DNN)</div>', unsafe_allow_html=True)
    rows = "".join(
        f'<div class="rk-row{" first" if i == 0 else ""}"><span class="rk-n">#{i+1}</span>'
        f'<span class="rk-name">{NAMA_ID.get(c, c)} <small>({c})</small></span>'
        f'<div class="rk-track"><div class="rk-fill" style="width:{max(pr*100, 0.6):.1f}%"></div></div>'
        f'<span class="rk-val">{pr*100:.1f}%</span></div>' for i, (c, pr) in enumerate(res[:5]))
    st.markdown(f'<div class="card">{rows}</div>', unsafe_allow_html=True)
    with st.expander("Lihat probabilitas semua 22 tanaman"):
        df = pd.DataFrame([(nama(c), round(pr * 100, 2)) for c, pr in res], columns=["Tanaman", "Probabilitas (%)"])
        df.index = range(1, len(df) + 1)
        st.dataframe(df, width="stretch")

with st.expander("Ringkasan data masukan"):
    cols = st.columns(4)
    for i, (f, v) in enumerate(zip(FEATURES, values)):
        lab, unit = FIELDS[f][0], FIELDS[f][1]
        cols[i % 4].metric(lab, f"{v:g} {unit}".strip())

with st.expander("Evaluasi model dan hasil eksperimen"):
    tabs = st.tabs(["DNN vs SVM", "Eksperimen hidden layer, neuron, learning rate", "Confusion matrix"])
    with tabs[0]:
        if df_cmp is not None:
            st.dataframe(df_cmp, hide_index=True, width="stretch")
            st.caption("Data uji 440 sampel. DNN: rata-rata 5 seed ± simpangan baku. "
                       "Selisih DNN dan SVM kecil, sehingga keduanya dapat dianggap setara pada dataset ini.")
        else:
            st.info("Letakkan `results/perbandingan_dnn_svm.csv` di folder results.")
        if os.path.exists("results/perbandingan_dnn_svm.png"):
            st.image("results/perbandingan_dnn_svm.png")
    with tabs[1]:
        ex = read_csv_safe("results/ringkasan_eksperimen.csv")
        if ex is not None:
            show = ex[["Tahap", "Model", "Parameter", "Val Acc (mean)", "Val Acc (std)", "Val F1 (mean)"]].copy()
            for c in ("Val Acc (mean)", "Val Acc (std)", "Val F1 (mean)"):
                show[c] = (show[c] * 100).round(2)
            show.columns = ["Tahap", "Model", "Parameter", "Akurasi val (%)", "± std", "F1 val (%)"]
            st.dataframe(show, hide_index=True, width="stretch")
            st.caption("Dipilih bertahap dengan data validasi; selisih antar-konfigurasi kecil, "
                       "jadi hasil ini berlaku untuk kombinasi yang diuji.")
        else:
            st.info("Letakkan `results/ringkasan_eksperimen.csv` di folder results.")
        for im in ("tahap1_kurva.png", "tahap2_kurva.png", "tahap3_kurva.png"):
            if os.path.exists(f"results/{im}"):
                st.image(f"results/{im}")
    with tabs[2]:
        a, b = st.columns(2)
        for col, im, ttl in ((a, "confusion_matrix_dnn.png", "DNN (seed 42)"), (b, "confusion_matrix_svm.png", "SVM")):
            if os.path.exists(f"results/{im}"):
                col.markdown(f"**{ttl}**")
                col.image(f"results/{im}")
        st.caption("Baris = label asli, kolom = prediksi. Angka di luar diagonal adalah kesalahan.")
    st.markdown("""
**Batasan:** model hanya mengenal 22 tanaman dan nilai dalam rentang data latih; data dari satu dataset publik
dan belum diuji di lapangan; faktor lain (jenis tanah, hama, harga pasar, musim) tidak dipertimbangkan.""")
