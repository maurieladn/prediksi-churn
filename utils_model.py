"""Fungsi bersama yang dipakai latih_model.py dan app.py."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Kolom yang dipakai (dipilih yang paling relevan agar aplikasi tidak terlalu panjang)
KOLOM_ANGKA = ["tenure", "MonthlyCharges", "TotalCharges", "LayananProteksi"]
KOLOM_KATEGORI = ["SeniorCitizen", "Partner", "Dependents", "InternetService",
                  "Contract", "PaperlessBilling", "PaymentMethod",
                  "PelangganBaru", "BiayaTinggi"]


def muat_data(path="churn.csv"):
    df = pd.read_csv(path)
    df = df.drop(columns="customerID")
    # TotalCharges terbaca sebagai teks karena ada isi kosong -> ubah ke angka (kosong jadi NaN)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def tambah_fitur(df):
    """Feature engineering sederhana (3 fitur baru)."""
    df = df.copy()
    df["PelangganBaru"] = (df["tenure"] <= 12).map({True: "Ya", False: "Tidak"})
    df["BiayaTinggi"] = (df["MonthlyCharges"] >= 70).map({True: "Ya", False: "Tidak"})
    df["LayananProteksi"] = ((df["OnlineSecurity"] == "Yes").astype(int)
                             + (df["TechSupport"] == "Yes").astype(int))
    return df


def buat_preprocessor():
    angka = Pipeline([("isi", SimpleImputer(strategy="median")),
                      ("skala", StandardScaler())])
    kategori = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("angka", angka, KOLOM_ANGKA),
                              ("kategori", kategori, KOLOM_KATEGORI)])
