from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="UMKM Insight & Forecasting",
    page_icon="📈",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parents[1]

st.title("📈 UMKM Insight & Forecasting")
st.markdown(
    "Platform analitik dan peramalan penjualan ritel berbasis data historis **Store Sales Time Series Forecasting** "
    "(54 toko × 33 kategori produk, periode 2013–2017) untuk mendukung perencanaan stok, strategi promosi, dan pengambilan keputusan bisnis."
)

# Ringkasan KPI utama proyek
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Data Historis", "3,00 juta baris", "2013–2017 (1.684 hari)", border=True)
k2.metric("Cakupan Seri Waktu", "1.782 seri", "54 toko × 33 kategori", border=True)
k3.metric("Model Final (Blend 50/50)", "XGBoost + HistGB", "Tanpa hari toko tutup", border=True)
k4.metric("Akurasi Holdout (1–15 Agu)", "WAPE 13,57%", "RMSLE 0,3923", border=True)

st.divider()

st.subheader("🧭 Navigasi Halaman Aplikasi")
c1, c2, c3 = st.columns(3)

with c1:
    with st.container(border=True):
        st.markdown("### 📊 1. Dashboard Penjualan")
        st.write(
            "Eksplorasi interaktif tren penjualan harian/mingguan/bulanan, kategori produk terlaris, "
            "pola kalender (hari/bulan/tanggal), dan dampak promosi per kategori dengan filter wilayah & toko."
        )
        st.page_link("pages/1_Dashboard.py", label="Buka Dashboard Penjualan →", icon="📊")

with c2:
    with st.container(border=True):
        st.markdown("### 🔍 2. Insight EDA Mendalam")
        st.write(
            "Galeri visualisasi hasil Exploratory Data Analysis (EDA): tren top-5 kategori (~79% penjualan), "
            "dampak gempa 2016, harga minyak WTI, sebaran toko/kota, korelasi, dan autokorelasi fitur."
        )
        st.page_link("pages/2_Insight_EDA.py", label="Buka Insight EDA →", icon="🔍")

with c3:
    with st.container(border=True):
        st.markdown("### 🔮 3. Prediksi Penjualan (16 Hari)")
        st.write(
            "Peramalan penjualan 16 hari ke depan (16–31 Agu 2017) per toko & kategori menggunakan "
            "**model final Blend 50/50 (XGBoost + HistGB)**, lengkap dengan simulasi skenario promo & evaluasi model."
        )
        st.page_link("pages/3_Prediksi_Penjualan.py", label="Buka Prediksi Penjualan →", icon="🔮")

st.divider()

with st.expander("ℹ️ Ringkasan Arsitektur Data & Pemodelan"):
    st.markdown(
        """
        - **Dataset Bersih (`data/processed/`):** `train_clean.parquet` (`3.000.888` baris, 0 missing value) dan `test_clean.parquet` (`28.512` baris, horizon 16 hari).
        - **Feature Engineering (`src/features.py`):** 46 fitur bebas *data leakage* (seluruh lag & rolling penjualan digeser minimal 16 hari ke belakang, plus fitur kalender, siklikal, promosi, harga minyak, hari libur, gajian, dan periode gempa).
        - **Model Final (`models/`):** Rata-rata 50/50 antara `final_xgb_noclosed.joblib` (*XGBoost Tuned*, UBJSON lintas-OS) dan `final_hgb_noclosed.joblib` (*HistGradientBoosting*), dilatih tanpa hari toko tutup untuk memperbaiki *underprediction* pada toko yang sempat tutup sementara (Toko 18 & 25).
        """
    )
