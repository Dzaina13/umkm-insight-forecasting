from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Dashboard Penjualan",
    page_icon="📊",
    layout="wide",
)

# Tentukan lokasi data yang aman untuk Streamlit Cloud.
DATA_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "processed"
    / "train_clean.parquet"
)


def format_ringkas(angka):
    """Format angka dengan pemisah Indonesia dan satuan ringkas."""
    angka = float(angka)
    if abs(angka) >= 1_000_000_000:
        return f"{angka / 1_000_000_000:.2f}".replace(".", ",") + " miliar"
    if abs(angka) >= 1_000_000:
        return f"{angka / 1_000_000:,.1f}".replace(",", "_").replace(".", ",").replace("_", ".") + " juta"

    teks = f"{angka:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return teks.rstrip("0").rstrip(",")


# Muat hanya kolom yang digunakan dan simpan hasilnya dalam cache.
@st.cache_data
def load_data():
    return pd.read_parquet(
        DATA_PATH,
        columns=[
            "date",
            "store_nbr",
            "family",
            "sales",
            "onpromotion",
            "state",
            "type",
        ],
    )


# Tampilkan judul dan sumber data dashboard.
st.title("Dashboard Penjualan")
st.caption("Sumber data: Kaggle Store Sales Favorita, train_clean.parquet.")
st.caption("Satuan penjualan adalah unit terjual (sebagian produk dihitung per kilogram).")

# Baca data dan siapkan rentang tanggal untuk filter.
df = load_data()
tanggal_min = df["date"].min().date()
tanggal_maks = df["date"].max().date()

# Sediakan filter tanggal, provinsi, dan kategori produk.
st.sidebar.header("Filter Dashboard")
rentang_tanggal = st.sidebar.date_input(
    "Rentang tanggal",
    value=(tanggal_min, tanggal_maks),
    min_value=tanggal_min,
    max_value=tanggal_maks,
)
if isinstance(rentang_tanggal, (tuple, list)):
    if len(rentang_tanggal) == 1:
        tanggal_awal = tanggal_akhir = rentang_tanggal[0]
    elif len(rentang_tanggal) >= 2:
        tanggal_awal, tanggal_akhir = rentang_tanggal[:2]
    else:
        tanggal_awal, tanggal_akhir = tanggal_min, tanggal_maks
else:
    tanggal_awal = tanggal_akhir = rentang_tanggal

pilihan_state = st.sidebar.multiselect(
    "Provinsi",
    options=sorted(df["state"].dropna().unique()),
    default=sorted(df["state"].dropna().unique()),
)
pilihan_family = st.sidebar.multiselect(
    "Kategori produk",
    options=sorted(df["family"].dropna().unique()),
    default=sorted(df["family"].dropna().unique()),
)

# Terapkan seluruh pilihan filter pada data.
awal = pd.Timestamp(tanggal_awal)
akhir = pd.Timestamp(tanggal_akhir) + pd.Timedelta(days=1)
df_terfilter = df.loc[
    (df["date"] >= awal)
    & (df["date"] < akhir)
    & df["state"].isin(pilihan_state)
    & df["family"].isin(pilihan_family)
]
if df_terfilter.empty:
    st.warning("Tidak ada data untuk filter yang dipilih.")
    st.stop()

# Hitung total penjualan, rata-rata per hari, dan jumlah unik.
total_penjualan = df_terfilter["sales"].sum()
penjualan_harian = df_terfilter.groupby("date", observed=True)["sales"].sum()
rata_rata_harian = penjualan_harian.mean()
jumlah_toko = df_terfilter["store_nbr"].nunique()
jumlah_kategori = df_terfilter["family"].nunique()

# Sajikan empat metrik utama dalam satu baris.
kolom_metrik = st.columns(4)
kolom_metrik[0].metric(
    "Total Unit Terjual",
    format_ringkas(total_penjualan),
    help=f"{total_penjualan:,.2f}".replace(",", "_").replace(".", ",").replace("_", "."),
)
kolom_metrik[1].metric(
    "Rata-rata Unit per Hari",
    f"{round(rata_rata_harian):,}".replace(",", "."),
)
kolom_metrik[2].metric("Jumlah Toko", f"{jumlah_toko:,}".replace(",", "."))
kolom_metrik[3].metric(
    "Jumlah Kategori Produk",
    f"{jumlah_kategori:,}".replace(",", "."),
)

tab_tren, tab_produk = st.tabs(["📈 Tren Penjualan", "🏆 Produk Terlaris"])

with tab_tren:
    pilihan_periode = st.radio(
        "Periode",
        ["Harian", "Mingguan", "Bulanan"],
        index=1,
        horizontal=True,
    )
    frekuensi = {
        "Harian": "D",
        "Mingguan": "W",
        "Bulanan": "MS",
    }[pilihan_periode]
    tren_penjualan = (
        df_terfilter.groupby(
            pd.Grouper(key="date", freq=frekuensi), observed=True
        )["sales"]
        .sum()
        .reset_index()
    )
    grafik_tren = px.line(
        tren_penjualan,
        x="date",
        y="sales",
        title=f"Tren Penjualan {pilihan_periode}",
        labels={"date": "Tanggal", "sales": "Total Unit Terjual"},
    )
    st.plotly_chart(grafik_tren, width="stretch")
    st.caption(
        "Catatan: (1) Data berakhir pada 15 Agustus 2017, sehingga periode "
        "terakhir hanya berisi sebagian hari (pada tampilan mingguan hanya 2 hari) "
        "dan terlihat turun tajam. (2) Data tidak memuat tanggal 25 Desember pada "
        "setiap tahun (kemungkinan toko tutup)."
    )

with tab_produk:
    jumlah_produk = st.slider("Top-N", min_value=5, max_value=20, value=10)
    total_per_kategori = (
        df_terfilter.groupby("family", observed=True)["sales"]
        .sum()
        .reset_index()
    )
    produk_terlaris = total_per_kategori.nlargest(jumlah_produk, "sales")
    produk_terlaris_grafik = produk_terlaris.sort_values(
        "sales", ascending=True
    )
    grafik_produk = px.bar(
        produk_terlaris_grafik,
        x="sales",
        y="family",
        orientation="h",
        title=f"Top {jumlah_produk} Kategori Produk Terlaris",
        labels={"sales": "Total Unit Terjual", "family": "Kategori Produk"},
    )
    st.plotly_chart(grafik_produk, width="stretch")

    tabel_produk = produk_terlaris.sort_values(
        "sales", ascending=False
    ).rename(
        columns={"family": "Kategori", "sales": "Total Unit"}
    ).copy()
    tabel_produk["Kontribusi (%)"] = (
        produk_terlaris["sales"]
        .div(total_penjualan)
        .mul(100)
    )
    st.dataframe(
        tabel_produk,
        hide_index=True,
        width="stretch",
        column_config={
            "Total Unit": st.column_config.NumberColumn(format="%d"),
            "Kontribusi (%)": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )