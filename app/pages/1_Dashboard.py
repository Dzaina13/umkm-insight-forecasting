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


@st.cache_data
def hitung_tanggal_aktif():
    data = load_data()
    total_per_hari = (
        data.groupby(["family", "date"], observed=True)["sales"]
        .sum()
        .reset_index()
    )
    family_index = total_per_hari.groupby("family", observed=True).size().index
    tanggal_aktif = (
        total_per_hari.loc[total_per_hari["sales"] > 0]
        .groupby("family", observed=True)["date"]
        .min()
    )
    tanggal_per_baris = total_per_hari["family"].map(tanggal_aktif)
    hari_nol = (
        total_per_hari.loc[
            (total_per_hari["date"] >= tanggal_per_baris)
            & (total_per_hari["sales"] == 0)
        ]
        .groupby("family", observed=True)
        .size()
    )
    tanggal_nol_terakhir = (
        total_per_hari.loc[
            (total_per_hari["date"] >= tanggal_per_baris)
            & (total_per_hari["sales"] == 0)
        ]
        .groupby("family", observed=True)["date"]
        .max()
    )
    hari_nol_penuh = total_per_hari.loc[
        (total_per_hari["date"] >= tanggal_per_baris)
        & (total_per_hari["sales"] == 0)
    ]
    tanggal_min_hari = (
        data["date"].min().to_datetime64().astype("datetime64[D]").astype("int64")
    )
    rentang_hari = (
        data["date"].max().to_datetime64().astype("datetime64[D]").astype("int64")
        - tanggal_min_hari
        + 1
    )
    kunci_hari_nol = (
        hari_nol_penuh["family"].cat.codes.to_numpy(dtype="int64")
        * rentang_hari
        + hari_nol_penuh["date"].to_numpy(dtype="datetime64[D]").astype("int64")
        - tanggal_min_hari
    )
    hasil = pd.DataFrame(index=family_index)
    hasil["tanggal_aktif"] = tanggal_aktif.reindex(family_index)
    hasil["hari_nol_setelah_aktif"] = hari_nol.reindex(
        family_index, fill_value=0
    ).astype(int)
    hasil["tanggal_nol_terakhir"] = tanggal_nol_terakhir.reindex(family_index)
    return hasil, kunci_hari_nol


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

with st.expander("ℹ️ Catatan Kualitas Data", expanded=False):
    info_tanggal_aktif, _ = hitung_tanggal_aktif()
    st.write(
        "Mulai Terjual = tanggal pertama kategori punya penjualan di seluruh "
        "toko. Hari Kosong = hari setelahnya saat total seluruh toko = 0. "
        "Karena 54 toko tidak mungkin sama-sama tidak menjual satu kategori "
        "berbulan-bulan, ini diduga data tidak tercatat, bukan penjualan nol "
        "sungguhan (dugaan, belum dikonfirmasi sumber data). Akibatnya, "
        "kenaikan penjualan 2013-2015 di tab Tren sebagian bisa berasal dari "
        "kategori yang baru tercatat, bukan pertumbuhan murni."
    )
    tabel_kualitas = info_tanggal_aktif.loc[
        (info_tanggal_aktif["hari_nol_setelah_aktif"] >= 100)
        | (info_tanggal_aktif["tanggal_aktif"] > pd.Timestamp("2013-12-31")),
        [
            "tanggal_aktif",
            "hari_nol_setelah_aktif",
            "tanggal_nol_terakhir",
        ],
    ].reset_index(names="Kategori")
    tabel_kualitas = tabel_kualitas.sort_values(
        "hari_nol_setelah_aktif", ascending=False
    ).rename(
        columns={
            "tanggal_aktif": "Mulai Terjual",
            "hari_nol_setelah_aktif": "Hari Kosong",
            "tanggal_nol_terakhir": "Terakhir Kosong",
        }
    )
    st.dataframe(tabel_kualitas, hide_index=True, width="stretch")

tab_tren, tab_produk, tab_pola = st.tabs(
    ["📈 Tren Penjualan", "🏆 Produk Terlaris", "📅 Pola & Faktor Penjualan"]
)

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
    jumlah_produk = st.slider(
        "Jumlah kategori teratas", min_value=5, max_value=20, value=10
    )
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
        title=f"{jumlah_produk} Kategori Produk Terlaris",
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

with tab_pola:
    nama_hari = {
        0: "Senin",
        1: "Selasa",
        2: "Rabu",
        3: "Kamis",
        4: "Jumat",
        5: "Sabtu",
        6: "Minggu",
    }
    nama_bulan = {
        1: "Januari",
        2: "Februari",
        3: "Maret",
        4: "April",
        5: "Mei",
        6: "Juni",
        7: "Juli",
        8: "Agustus",
        9: "September",
        10: "Oktober",
        11: "November",
        12: "Desember",
    }
    singkatan_bulan = {
        1: "Jan",
        2: "Feb",
        3: "Mar",
        4: "Apr",
        5: "Mei",
        6: "Jun",
        7: "Jul",
        8: "Agu",
        9: "Sep",
        10: "Okt",
        11: "Nov",
        12: "Des",
    }

    harian = (
        df_terfilter.groupby("date", observed=True)["sales"]
        .sum()
        .reset_index()
    )
    rerata_tahunan = harian.groupby(
        harian["date"].dt.year, observed=True
    )["sales"].transform("mean")
    harian["indeks"] = harian["sales"].div(rerata_tahunan)
    harian["hari_ke"] = harian["date"].dt.day_of_week
    harian["hari"] = harian["hari_ke"].map(nama_hari)
    harian["bulan_ke"] = harian["date"].dt.month
    harian["bulan"] = harian["bulan_ke"].map(singkatan_bulan)
    harian["tanggal"] = harian["date"].dt.day

    st.subheader("Pola Penjualan Kalender")
    indeks_hari = (
        harian.groupby("hari_ke", observed=True)["indeks"]
        .mean()
        .reset_index()
    )
    indeks_hari["hari"] = indeks_hari["hari_ke"].map(nama_hari)
    grafik_hari = px.bar(
        indeks_hari,
        x="hari",
        y="indeks",
        title="Rata-rata Indeks per Hari dalam Seminggu",
        labels={
            "hari": "Hari",
            "indeks": "Indeks Penjualan (1,0 = rata-rata)",
        },
    )
    grafik_hari.add_hline(y=1.0, line_dash="dash")

    indeks_bulan = (
        harian.groupby("bulan_ke", observed=True)["indeks"]
        .mean()
        .reset_index()
        .sort_values("bulan_ke")
    )
    indeks_bulan["bulan"] = indeks_bulan["bulan_ke"].map(singkatan_bulan)
    grafik_bulan = px.bar(
        indeks_bulan,
        x="bulan",
        y="indeks",
        title="Rata-rata Indeks per Bulan",
        labels={
            "bulan": "Bulan",
            "indeks": "Indeks Penjualan (1,0 = rata-rata)",
        },
    )
    grafik_bulan.add_hline(y=1.0, line_dash="dash")

    indeks_tanggal = (
        harian.groupby("tanggal", observed=True)["indeks"]
        .mean()
        .reset_index()
        .sort_values("tanggal")
    )
    grafik_tanggal = px.bar(
        indeks_tanggal,
        x="tanggal",
        y="indeks",
        title="Rata-rata Indeks per Tanggal dalam Bulan",
        labels={
            "tanggal": "Tanggal",
            "indeks": "Indeks Penjualan (1,0 = rata-rata)",
        },
    )
    grafik_tanggal.add_hline(y=1.0, line_dash="dash")

    kolom_hari, kolom_bulan = st.columns(2)
    kolom_hari.plotly_chart(grafik_hari, width="stretch")
    kolom_bulan.plotly_chart(grafik_bulan, width="stretch")
    st.plotly_chart(grafik_tanggal, width="stretch")
    st.caption(
        "Indeks = penjualan harian dibagi rata-rata harian pada tahun yang sama, "
        "agar tidak terpengaruh kenaikan antar tahun dan data 2017 yang hanya "
        "sampai Agustus. Tanggal 25 Desember tidak ada di data."
    )

    st.subheader("Efek Promosi per Kategori")
    baris_promo = df["onpromotion"] > 0
    tanggal_promo_awal = df.loc[baris_promo, "date"].min()
    if pd.isna(tanggal_promo_awal):
        st.info("Data tidak memuat tanggal dengan promosi.")
        tanggal_promo_terformat = "tidak tersedia"
    else:
        info_tanggal_aktif, kunci_hari_nol = hitung_tanggal_aktif()
        tanggal_min_hari = (
            df["date"].min().to_datetime64().astype("datetime64[D]").astype("int64")
        )
        rentang_hari = (
            df["date"].max().to_datetime64().astype("datetime64[D]").astype("int64")
            - tanggal_min_hari
            + 1
        )
        kunci_baris = (
            df_terfilter["family"].cat.codes.to_numpy(dtype="int64")
            * rentang_hari
            + df_terfilter["date"]
            .to_numpy(dtype="datetime64[D]")
            .astype("int64")
            - tanggal_min_hari
        )
        mask_hari_nol = pd.Index(kunci_baris).isin(kunci_hari_nol)
        data_promosi = df_terfilter.loc[~mask_hari_nol]
        tanggal_aktif_baris = df_terfilter["family"].map(
            info_tanggal_aktif["tanggal_aktif"]
        )
        bulan_promo_awal = tanggal_promo_awal.to_period("M")
        bulan_baris = data_promosi["date"].dt.to_period("M")
        mask_sejak_promo = (
            (bulan_baris >= bulan_promo_awal)
            & (data_promosi["date"] >= tanggal_aktif_baris.loc[data_promosi.index])
        )
        data_promosi = data_promosi.loc[mask_sejak_promo].copy()
        data_promosi["bulan"] = data_promosi["date"].dt.to_period("M")
        data_promosi["promo"] = data_promosi["onpromotion"].gt(0)
        rata_rata_bulanan = (
            data_promosi.groupby(
                ["family", "bulan", "promo"], observed=True
            )["sales"]
            .mean()
            .unstack("promo")
            .reindex(columns=[False, True])
        )
        bulan_dengan_dua_status = rata_rata_bulanan.dropna(
            subset=[False, True]
        )
        rasio_bulanan = bulan_dengan_dua_status.loc[
            bulan_dengan_dua_status[False] != 0
        ]
        rasio_bulanan = rasio_bulanan[True].div(rasio_bulanan[False])
        rasio_promo = (
            rasio_bulanan.groupby(level="family", observed=True)
            .median()
            .rename("rasio")
            .reset_index()
            .sort_values("rasio", ascending=True)
        )

        if rasio_promo.empty:
            st.info(
                "Tidak ada kategori yang memenuhi syarat untuk menghitung "
                "rasio promosi pada filter yang dipilih."
            )
        else:
            grafik_promo = px.bar(
                rasio_promo,
                x="rasio",
                y="family",
                orientation="h",
                title="Rasio Penjualan Saat Promo vs Tanpa Promo (skala log)",
                labels={
                    "rasio": "Rasio Penjualan",
                    "family": "Kategori Produk",
                },
            )
            grafik_promo.add_vline(x=1.0, line_dash="dash")
            grafik_promo.update_xaxes(
                type="log",
                tickvals=[1, 2, 3, 5, 10, 20, 30],
                ticktext=["1", "2", "3", "5", "10", "20", "30"],
            )
            grafik_promo.update_yaxes(dtick=1)
            grafik_promo.update_layout(
                height=max(400, 28 * len(rasio_promo))
            )
            st.plotly_chart(grafik_promo, width="stretch")

        tanggal_promo_terformat = (
            f"{tanggal_promo_awal.day:02d} "
            f"{nama_bulan[tanggal_promo_awal.month]} "
            f"{tanggal_promo_awal.year}"
        )

    st.caption(
        "Rasio dihitung per bulan (promo vs tanpa promo pada bulan yang sama, "
        "supaya tidak terpengaruh tren dan musim), lalu diambil nilai tengahnya "
        "(median) per kategori. Hari saat total penjualan kategori di seluruh "
        "toko = 0 dikeluarkan karena diduga data tidak tercatat. Ini hubungan, "
        "bukan sebab-akibat: promo cenderung dipasang pada toko yang ramai. "
        f"Data promosi baru ada sejak {tanggal_promo_terformat}."
    )