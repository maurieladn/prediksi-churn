"""
Mini Project ML End-to-End (CRISP-DM)
Topik : Prediksi Pelanggan Berhenti Berlangganan (Customer Churn) - Telco
Jalankan: python latih_model.py
Hasil  : grafik/ , hasil_evaluasi.csv , model_terbaik.joblib
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)

from utils_model import muat_data, tambah_fitur, buat_preprocessor, KOLOM_ANGKA, KOLOM_KATEGORI

os.makedirs("grafik", exist_ok=True)

# ------------------------------------------------------------------
# TAHAP 1-2: BUSINESS & DATA UNDERSTANDING (EDA)
# ------------------------------------------------------------------
df = muat_data("churn.csv")
print("Ukuran data:", df.shape)
print("\nDistribusi kelas (1 = churn):\n", df["Churn"].value_counts())
print("Persentase churn: %.1f%%" % (df["Churn"].mean() * 100))
print("\nMissing value:\n", df.isna().sum()[df.isna().sum() > 0])

# Cek outlier dengan aturan IQR (hanya dihitung, tidak dibuang)
print("\nJumlah outlier (IQR):")
for k in ["tenure", "MonthlyCharges", "TotalCharges"]:
    q1, q3 = df[k].quantile([0.25, 0.75])
    n = ((df[k] < q1 - 1.5 * (q3 - q1)) | (df[k] > q3 + 1.5 * (q3 - q1))).sum()
    print(f"  {k}: {n}")

# Grafik EDA
plt.figure(figsize=(4, 3))
sns.countplot(x="Churn", data=df)
plt.title("Distribusi Churn (0 = bertahan, 1 = churn)")
plt.tight_layout(); plt.savefig("grafik/1_distribusi_churn.png", dpi=120); plt.close()

plt.figure(figsize=(6, 3.5))
sns.countplot(x="Contract", hue="Churn", data=df)
plt.title("Churn Berdasarkan Jenis Kontrak")
plt.tight_layout(); plt.savefig("grafik/2_churn_per_kontrak.png", dpi=120); plt.close()

plt.figure(figsize=(6, 3.5))
sns.boxplot(x="Churn", y="tenure", data=df)
plt.title("Lama Berlangganan (bulan) vs Churn")
plt.tight_layout(); plt.savefig("grafik/3_tenure_vs_churn.png", dpi=120); plt.close()

print("\nRata-rata churn per kontrak:\n", df.groupby("Contract")["Churn"].mean().round(3))
print("\nRata-rata tenure: churn=%.1f, bertahan=%.1f" % (
    df[df.Churn == 1]["tenure"].mean(), df[df.Churn == 0]["tenure"].mean()))

# ------------------------------------------------------------------
# TAHAP 3: DATA PREPARATION
# ------------------------------------------------------------------
df = tambah_fitur(df)                       # feature engineering
X = df[KOLOM_ANGKA + KOLOM_KATEGORI]
y = df["Churn"]

# Bagi data (stratify = proporsi churn dijaga sama di data latih & uji)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("\nData latih:", X_train.shape, "| Data uji:", X_test.shape)
# Missing value (TotalCharges) -> median, scaling & one-hot encoding ada di dalam pipeline
# Imbalance -> class_weight="balanced" (Decision Tree & Random Forest)

# ------------------------------------------------------------------
# TAHAP 4: MODELING (3 algoritma + GridSearchCV + Stratified K-Fold)
# ------------------------------------------------------------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

kandidat = {
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=42),
        # max_depth, min_samples_leaf, ccp_alpha = teknik pruning
        {"model__max_depth": [3, 5, 7],
         "model__min_samples_leaf": [10, 30],
         "model__ccp_alpha": [0.0, 0.001]}),
    "KNN": (
        KNeighborsClassifier(),
        {"model__n_neighbors": [5, 11, 21, 31],
         "model__weights": ["uniform", "distance"]}),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
        {"model__n_estimators": [100, 200],
         "model__max_depth": [5, 8],
         "model__min_samples_leaf": [5, 20]}),
}

hasil, model_jadi, param_terbaik = [], {}, {}
for nama, (algoritma, grid) in kandidat.items():
    pipa = Pipeline([("prep", buat_preprocessor()), ("model", algoritma)])
    gs = GridSearchCV(pipa, grid, cv=skf, scoring="f1", n_jobs=-1)
    gs.fit(X_train, y_train)
    model_jadi[nama] = gs.best_estimator_
    param_terbaik[nama] = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}

    # ------------------------------------------------------------------
    # TAHAP 5: EVALUATION (data uji)
    # ------------------------------------------------------------------
    pred = gs.predict(X_test)
    proba = gs.predict_proba(X_test)[:, 1]
    hasil.append({
        "Model": nama,
        "F1 (CV)": round(gs.best_score_, 3),
        "Akurasi": round(accuracy_score(y_test, pred), 3),
        "Presisi": round(precision_score(y_test, pred), 3),
        "Recall": round(recall_score(y_test, pred), 3),
        "F1": round(f1_score(y_test, pred), 3),
        "ROC-AUC": round(roc_auc_score(y_test, proba), 3),
    })

tabel = pd.DataFrame(hasil)
print("\n=== PERBANDINGAN MODEL (data uji) ===")
print(tabel.to_string(index=False))
print("\nParameter terbaik:")
for n, p in param_terbaik.items():
    print(" -", n, p)
tabel.to_csv("hasil_evaluasi.csv", index=False)

nama_terbaik = tabel.sort_values("F1", ascending=False).iloc[0]["Model"]
terbaik = model_jadi[nama_terbaik]
print("\nModel terbaik:", nama_terbaik)

# Confusion matrix
cm = confusion_matrix(y_test, terbaik.predict(X_test))
print("Confusion matrix:\n", cm)
plt.figure(figsize=(4, 3))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Bertahan", "Churn"], yticklabels=["Bertahan", "Churn"])
plt.xlabel("Prediksi"); plt.ylabel("Aktual"); plt.title(nama_terbaik)
plt.tight_layout(); plt.savefig("grafik/4_confusion_matrix.png", dpi=120); plt.close()

# Kurva ROC ketiga model
plt.figure(figsize=(5, 4))
for n, m in model_jadi.items():
    fpr, tpr, _ = roc_curve(y_test, m.predict_proba(X_test)[:, 1])
    plt.plot(fpr, tpr, label=n)
plt.plot([0, 1], [0, 1], "k--", label="Acak")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.legend()
plt.title("Kurva ROC")
plt.tight_layout(); plt.savefig("grafik/5_kurva_roc.png", dpi=120); plt.close()

# Fitur penting (khusus model berbasis pohon)
if hasattr(terbaik.named_steps["model"], "feature_importances_"):
    nama_fitur = terbaik.named_steps["prep"].get_feature_names_out()
    penting = pd.Series(terbaik.named_steps["model"].feature_importances_,
                        index=[n.split("__")[1] for n in nama_fitur]).sort_values(ascending=False)
    print("\n10 fitur terpenting:\n", penting.head(10).round(3))
    penting.head(10).sort_values().plot.barh(figsize=(6, 4), title="10 Fitur Terpenting")
    plt.tight_layout(); plt.savefig("grafik/6_fitur_penting.png", dpi=120); plt.close()

# ------------------------------------------------------------------
# TAHAP 6: DEPLOYMENT -> simpan model untuk aplikasi Streamlit
# ------------------------------------------------------------------
joblib.dump({"model": terbaik, "nama_model": nama_terbaik}, "model_terbaik.joblib")
with open("param_terbaik.json", "w") as f:
    json.dump({"nama_model": nama_terbaik, "param": param_terbaik[nama_terbaik]}, f)
print("\nModel tersimpan -> model_terbaik.joblib")
