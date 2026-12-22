"""
Aplikasi prediksi churn pelanggan (Streamlit).
Jalankan lokal : streamlit run app.py
"""
import json
import joblib
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from utils_model import (muat_data, tambah_fitur, buat_preprocessor,
                         KOLOM_ANGKA, KOLOM_KATEGORI)

st.set_page_config(page_title="Prediksi Churn Pelanggan", page_icon="📞")


@st.cache_resource
def muat_model():
    """Muat model tersimpan. Jika versi library berbeda (gagal dibuka),
    model dilatih ulang otomatis dengan parameter terbaik."""
    try:
        paket = joblib.load("model_terbaik.joblib")
        return paket["model"], paket["nama_model"]
    except Exception:
        with open("param_terbaik.json") as f:
            info = json.load(f)
        kelas = {"Decision Tree": DecisionTreeClassifier,
                 "KNN": KNeighborsClassifier,
                 "Random Forest": RandomForestClassifier}[info["nama_model"]]
        extra = {} if info["nama_model"] == "KNN" else {"class_weight": "balanced", "random_state": 42}
        df = tambah_fitur(muat_data("churn.csv"))
        model = Pipeline([("prep", buat_preprocessor()),
                          ("model", kelas(**info["param"], **extra))])
        model.fit(df[KOLOM_ANGKA + KOLOM_KATEGORI], df["Churn"])
        return model, info["nama_model"]


model, nama_model = muat_model()

st.title("📞 Prediksi Churn Pelanggan Telekomunikasi")
st.write(f"Model yang dipakai: **{nama_model}**. Isi data pelanggan, lalu klik *Prediksi* "
         "untuk melihat peluang pelanggan berhenti berlangganan.")

col1, col2 = st.columns(2)
with col1:
    tenure = st.slider("Lama berlangganan (bulan)", 0, 72, 12)
    kontrak = st.selectbox("Jenis kontrak", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Layanan internet", ["DSL", "Fiber optic", "No"])
    bulanan = st.number_input("Biaya per bulan ($)", 15.0, 125.0, 70.0)
    bayar = st.selectbox("Metode pembayaran", ["Electronic check", "Mailed check",
                                               "Bank transfer (automatic)",
                                               "Credit card (automatic)"])
with col2:
    senior = st.selectbox("Pelanggan lansia?", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
    partner = st.selectbox("Punya pasangan?", ["Yes", "No"])
    tanggungan = st.selectbox("Punya tanggungan?", ["Yes", "No"])
    keamanan = st.selectbox("Layanan keamanan online", ["Yes", "No", "No internet service"])
    teknis = st.selectbox("Dukungan teknis", ["Yes", "No", "No internet service"])
    paperless = st.selectbox("Tagihan tanpa kertas?", ["Yes", "No"])

if st.button("Prediksi", type="primary"):
    data = pd.DataFrame([{
        "SeniorCitizen": senior, "Partner": partner, "Dependents": tanggungan,
        "tenure": tenure, "InternetService": internet, "OnlineSecurity": keamanan,
        "TechSupport": teknis, "Contract": kontrak, "PaperlessBilling": paperless,
        "PaymentMethod": bayar, "MonthlyCharges": bulanan,
        "TotalCharges": tenure * bulanan,       # perkiraan total tagihan
    }])
    data = tambah_fitur(data)[KOLOM_ANGKA + KOLOM_KATEGORI]
    peluang = model.predict_proba(data)[0][1]

    st.metric("Peluang pelanggan churn", f"{peluang:.0%}")
    st.progress(float(peluang))
    if peluang >= 0.5:
        st.error("Risiko churn TINGGI. Pertimbangkan memberi promo atau penawaran kontrak jangka panjang.")
    else:
        st.success("Risiko churn RENDAH. Pelanggan kemungkinan besar bertahan.")

with st.expander("Lihat hasil perbandingan model"):
    st.dataframe(pd.read_csv("hasil_evaluasi.csv"), hide_index=True)
st.caption("Proyek mini machine learning untuk tugas kuliah. Dataset: Telco Customer Churn.")
