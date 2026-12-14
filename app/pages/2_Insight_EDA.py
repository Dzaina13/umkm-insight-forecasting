from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="Insight EDA Mendalam",
    page_icon="🔍",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parents[2]
EDA_FIG_DIR = ROOT_DIR / "reports" / "figures_eda"


def tampilkan_gambar(filename: str, judul: str, catatan: str):
    path = EDA_FIG_DIR / filename
    with st.container(border=True):
        st.markdown(f"#### {judul}")
        if path.exists():
            st.image(str(path), width="stretch")
        else:
            st.warning(f"Grafik `{filename}` belum ditemukan di `reports/figures_eda/`.")
        st.caption(catatan)


st.title("🔍 Insight EDA Mendalam")
st.markdown(
    "Visualisasi hasil **Exploratory Data Analysis (EDA) & Feature Engineering** untuk melengkapi dashboard interaktif, "
    "mencakup faktor eksternal (gempa & harga minyak), distribusi toko/kota, korelasi, dan struktur autokorelasi deret waktu."
)

# Sorotan temuan utama EDA (Role 2)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Kontribusi Top 5 Kategori", "±79%", "GROCERY I, BEVERAGES, PRODUCE, CLEANING, DAIRY", border=True)
m2.metric("Puncak Penjualan", "Akhir Pekan & Des", "Juga tinggi di tanggal 1–3 tiap bulan", border=True)
m3.metric("Dampak Promo & Libur", "Positif Kuat", "Mendorong lonjakan volume penjualan", border=True)
m4.metric("Temuan Kualitas Data", "11 Kategori Kosong", "Penjualan 0 serentak di 2013–2015", border=True)

st.info(
    "**Catatan Penting untuk Analisis & Modeling:** Terdapat 11 kategori produk dengan penjualan 0 di seluruh toko selama "
    "beberapa bulan pada 2013–2015 (indikasi data belum tercatat/hilang), serta kategori **SCHOOL AND OFFICE SUPPLIES** "
    "yang sangat sensitif terhadap musim tahun ajaran baru & promosi."
)

tab_eksternal, tab_fitur, tab_galeri = st.tabs(
    [
        "🌍 Faktor Eksternal & Wilayah",
        "🔬 Korelasi, Autokorelasi & Fitur",
        "🖼️ Ringkasan Tren & Musiman",
    ]
)

with tab_eksternal:
    col1, col2 = st.columns(2)
    with col1:
        tampilkan_gambar(
            "04_tren_top5.png",
            "Tren Penjualan 5 Kategori Terlaris",
            "Lima kategori teratas menyumbang ±79% dari total unit terjual dan menjadi penggerak utama pola penjualan harian.",
        )
        tampilkan_gambar(
            "07_minyak.png",
            "Hubungan Harga Minyak (WTI) vs Penjualan",
            "Harga minyak dunia (dcoilwtico) mencerminkan kondisi makroekonomi Ekuador dan digunakan sebagai fitur eksternal model.",
        )
    with col2:
        tampilkan_gambar(
            "06_gempa.png",
            "Analisis Dampak Periode Gempa (April–Mei 2016)",
            "Terjadi lonjakan pembelian kebutuhan pokok (terutama air & bahan pangan) sesaat setelah gempa 16 April 2016.",
        )
        tampilkan_gambar(
            "08_toko_kota.png",
            "Sebaran Penjualan per Toko & Kota",
            "Performa penjualan bervariasi signifikan antar kota dan klaster toko, sehingga identitas toko/kota/tipe menjadi fitur penting.",
        )

with tab_fitur:
    col1, col2 = st.columns(2)
    with col1:
        tampilkan_gambar(
            "09_korelasi_fitur.png",
            "Matriks Korelasi Antar Fitur",
            "Memetakan hubungan antar fitur numerik, promosi, harga minyak, dan lag penjualan untuk menghindari multikolinearitas berlebih.",
        )
        tampilkan_gambar(
            "11_importance_fitur_eda.png",
            "Feature Importance (Analisis EDA)",
            "Fitur historis (rolling mean & lag penjualan) serta promosi menjadi prediktor paling kuat — selaras dengan 46 fitur di src/features.py.",
        )
    with col2:
        tampilkan_gambar(
            "10_autokorelasi.png",
            "Analisis Autokorelasi (ACF / Lag Mingguan)",
            "Puncak autokorelasi berulang tiap kelipatan 7 hari (lag 7, 14, 21, 28) mengonfirmasi pola musiman mingguan yang sangat kuat.",
        )
        with st.container(border=True):
            st.markdown("#### 📌 Kesimpulan Integrasi Fitur ke Modeling")
            st.markdown(
                """
                - **46 fitur di `src/features.py`** telah mengakomodasi seluruh pola utama EDA: lag mingguan aman (`lag 16, 21, 28, 35, 42, 56`), `sales_same_dow_mean_4w`, statistik rolling, fitur kalender/siklikal, promosi, harga minyak, libur, gajian, dan periode gempa.
                - Eksperimen reduksi fitur (37 fitur) pada EDA menunjukkan selisih performa yang tidak signifikan terhadap 46 fitur standar, sehingga **46 fitur penuh tetap dipertahankan** demi kestabilan pipeline.
                """
            )

with tab_galeri:
    col1, col2 = st.columns(2)
    with col1:
        tampilkan_gambar(
            "01_tren_harian.png",
            "Tren Penjualan Harian (2013–2017)",
            "Menunjukkan tren pertumbuhan jangka panjang, fluktuasi mingguan, dan lonjakan musiman akhir tahun.",
        )
        tampilkan_gambar(
            "03_produk_terlaris.png",
            "Peringkat Kategori Produk Terlaris",
            "Distribusi penjualan sangat terkonsentrasi pada kategori kebutuhan pokok (GROCERY I, BEVERAGES, PRODUCE).",
        )
    with col2:
        tampilkan_gambar(
            "02_tren_bulanan.png",
            "Tren Penjualan Bulanan",
            "Memperlihatkan pertumbuhan rata-rata penjualan antar tahun dari 2013 hingga 2017.",
        )
        tampilkan_gambar(
            "05_pola_musiman.png",
            "Pola Musiman (Hari, Tanggal & Bulan)",
            "Penjualan memuncak di akhir pekan (Sabtu–Minggu), awal bulan/gajian (tgl 1–3 & 15), serta bulan Desember.",
        )
