# Prediksi Churn Pelanggan Telekomunikasi

Mini project machine learning (CRISP-DM). Dataset: Telco Customer Churn.
Model: Decision Tree, KNN, Random Forest (GridSearchCV + Stratified K-Fold). Aplikasi: Streamlit.

## Isi folder
- `latih_model.py`  : EDA, preprocessing, pelatihan, evaluasi (jalankan dulu)
- `utils_model.py`  : fungsi bersama (muat data, fitur baru, preprocessor)
- `app.py`          : aplikasi Streamlit
- `churn.csv`       : dataset
- `model_terbaik.joblib`, `param_terbaik.json`, `hasil_evaluasi.csv` : hasil pelatihan
- `grafik/`         : gambar EDA dan evaluasi untuk laporan/slide

## Jalankan di komputer
    pip install -r requirements.txt
    python latih_model.py
    streamlit run app.py

## Deploy ke Streamlit Community Cloud
1. Upload seluruh isi folder ini ke repository GitHub (public).
2. Buka share.streamlit.io, login dengan akun GitHub.
3. Klik "Create app" > pilih repository > branch `main` > Main file path: `app.py`.
4. Klik Deploy. Setelah selesai, salin tautan aplikasinya ke laporan.
