from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

WARNA_UTAMA = "#0F766E"
WARNA_AKSEN = "#F59E0B"
WARNA_NETRAL = "#94A3B8"
WARNA_GARIS_REFERENSI = "#64748B"


def rapikan_grafik(fig, tinggi=None):
    grafik_garis = any(trace.type == "scatter" for trace in fig.data)
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title={"x": 0, "xanchor": "left", "font": {"size": 18}},
        margin={"l": 12, "r": 12, "t": 48, "b": 12},
        hovermode="x unified" if grafik_garis else "closest",
        font={"family": "sans-serif", "color": "#1F2937"},
        separators=",.",
    )
    fig.update_xaxes(
        showgrid=not grafik_garis,
        gridcolor="#E5E7EB",
        gridwidth=0.6,
        zeroline=False,
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E5E7EB",
        gridwidth=0.6,
        zeroline=False,
        automargin=True,
    )
    if tinggi is not None:
        fig.update_layout(height=tinggi)
    return fig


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
def ambil_periode_gempa():
    data = pd.read_parquet(
        DATA_PATH,
        columns=["date", "is_earthquake_period"],
    )
    periode = data.loc[data["is_earthquake_period"] == 1, "date"]
    if periode.empty:
        return None
    return pd.Timestamp(periode.min()), pd.Timestamp(periode.max())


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
    hari_nol_penuh = hari_nol_penuh.sort_values(["family", "date"]).copy()
    urutan_tanggal = pd.Series(
        range(total_per_hari["date"].nunique()),
        index=sorted(total_per_hari["date"].unique()),
    )
    hari_nol_penuh["_urutan_tanggal"] = hari_nol_penuh["date"].map(urutan_tanggal)
    awal_rangkaian = (
        hari_nol_penuh["family"].ne(hari_nol_penuh["family"].shift())
        | hari_nol_penuh["_urutan_tanggal"].diff().ne(1)
    )
    hari_nol_penuh["_rangkaian"] = awal_rangkaian.cumsum()
    rangkaian_kosong = hari_nol_penuh.groupby(
        ["family", "_rangkaian"], observed=True, sort=False
    ).agg(
        kosong_terlama_hari=("date", "size"),
        kosong_terlama_mulai=("date", "min"),
        kosong_terlama_selesai=("date", "max"),
    )
    indeks_rangkaian_terlama = rangkaian_kosong.groupby(
        level="family", observed=True
    )["kosong_terlama_hari"].idxmax()
    kosong_terlama = rangkaian_kosong.loc[indeks_rangkaian_terlama].droplevel(
        "_rangkaian"
    )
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
    hasil["kosong_terlama_hari"] = kosong_terlama[
        "kosong_terlama_hari"
    ].reindex(family_index, fill_value=0).astype(int)
    hasil["kosong_terlama_mulai"] = kosong_terlama[
        "kosong_terlama_mulai"
    ].reindex(family_index)
    hasil["kosong_terlama_selesai"] = kosong_terlama[
        "kosong_terlama_selesai"
    ].reindex(family_index)
    return hasil, kunci_hari_nol


def pilih_kategori_bermasalah(info_tanggal_aktif):
    return info_tanggal_aktif.index[
        (info_tanggal_aktif["kosong_terlama_hari"] >= 30)
        | (info_tanggal_aktif["tanggal_aktif"] > pd.Timestamp("2013-12-31"))
    ]


@st.cache_data
def hitung_dampak_tren():
    data = load_data().copy()
    data["sales"] = data["sales"].astype("float64")
    info_tanggal_aktif, _ = hitung_tanggal_aktif()
    kategori_bermasalah = pilih_kategori_bermasalah(info_tanggal_aktif)
    semua_harian = data.groupby("date", observed=True)["sales"].sum()
    tanpa_kategori_harian = (
        data.loc[~data["family"].isin(kategori_bermasalah)]
        .groupby("date", observed=True)["sales"]
        .sum()
        .reindex(semua_harian.index, fill_value=0)
    )
    harian = pd.DataFrame(
        {
            "semua": semua_harian,
            "tanpa_kategori_bermasalah": tanpa_kategori_harian,
        }
    )
    harian = harian.loc[harian.index.year.isin([2013, 2014, 2015, 2016])].copy()
    harian["tahun"] = harian.index.year
    dampak = (
        harian.groupby("tahun", observed=True)[
            ["semua", "tanpa_kategori_bermasalah"]
        ]
        .mean()
        .rename(
            columns={
                "semua": "Rata-rata Unit/Hari (Semua)",
                "tanpa_kategori_bermasalah": "Rata-rata Unit/Hari (Tanpa Kategori Bermasalah)",
            }
        )
    )
    dampak["Porsi Kategori Bermasalah (%)"] = (
        dampak["Rata-rata Unit/Hari (Semua)"].sub(
            dampak["Rata-rata Unit/Hari (Tanpa Kategori Bermasalah)"]
        )
        .div(dampak["Rata-rata Unit/Hari (Semua)"])
        .mul(100)
    )
    dampak["Kenaikan YoY Semua (%)"] = (
        dampak["Rata-rata Unit/Hari (Semua)"].pct_change().mul(100)
    )
    dampak["Kenaikan YoY Tanpa (%)"] = (
        dampak["Rata-rata Unit/Hari (Tanpa Kategori Bermasalah)"].pct_change().mul(100)
    )
    return dampak.reset_index().rename(columns={"tahun": "Tahun"})[
        [
            "Tahun",
            "Rata-rata Unit/Hari (Semua)",
            "Rata-rata Unit/Hari (Tanpa Kategori Bermasalah)",
            "Porsi Kategori Bermasalah (%)",
            "Kenaikan YoY Semua (%)",
            "Kenaikan YoY Tanpa (%)",
        ]
    ]


# Tampilkan judul dan sumber data dashboard.
st.title("Dashboard Penjualan")
st.caption(
    "Sumber: Kaggle Store Sales (Favorita) · Satuan: unit terjual "
    "(sebagian produk dihitung per kilogram)"
)

# Baca data dan siapkan rentang tanggal untuk filter.
df = load_data()
tanggal_min = df["date"].min().date()
tanggal_maks = df["date"].max().date()
nama_bulan_indonesia = {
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


def format_tanggal_indonesia(tanggal):
    return (
        f"{tanggal.day} {nama_bulan_indonesia[tanggal.month]} "
        f"{tanggal.year}"
    )


nama_bulan_singkat = {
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


st.badge(
    f"Data: {format_tanggal_indonesia(tanggal_min)} - "
    f"{format_tanggal_indonesia(tanggal_maks)}"
)

# Sediakan filter tanggal, provinsi, dan kategori produk.
st.sidebar.header("Filter Dashboard")
st.sidebar.caption("Kosongkan pilihan untuk menampilkan semua.")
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
    default=[],
    placeholder="Semua provinsi",
)
pilihan_family = st.sidebar.multiselect(
    "Kategori produk",
    options=sorted(df["family"].dropna().unique()),
    default=[],
    placeholder="Semua kategori",
)

# Terapkan seluruh pilihan filter pada data.
awal = pd.Timestamp(tanggal_awal)
akhir = pd.Timestamp(tanggal_akhir) + pd.Timedelta(days=1)
df_terfilter = df.loc[
    (df["date"] >= awal)
    & (df["date"] < akhir)
    & (df["state"].isin(pilihan_state) if pilihan_state else True)
    & (df["family"].isin(pilihan_family) if pilihan_family else True)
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
penjualan_bulanan = penjualan_harian.resample("MS").sum()
if df_terfilter["date"].min().day > 1:
    penjualan_bulanan = penjualan_bulanan.iloc[1:]
tanggal_akhir_terfilter = df_terfilter["date"].max()
akhir_bulan_terfilter = tanggal_akhir_terfilter + pd.offsets.MonthEnd(0)
if tanggal_akhir_terfilter.normalize() < akhir_bulan_terfilter.normalize():
    penjualan_bulanan = penjualan_bulanan.iloc[:-1]
opsi_sparkline_total = {}
if len(penjualan_bulanan) >= 2:
    opsi_sparkline_total = {
        "chart_data": penjualan_bulanan.tolist(),
        "chart_type": "area",
    }
rata_rata_bulanan = penjualan_harian.resample("MS").mean().tolist()
kolom_metrik[0].metric(
    "Total Unit Terjual",
    format_ringkas(total_penjualan),
    help=f"{total_penjualan:,.2f}".replace(",", "_").replace(".", ",").replace("_", "."),
    border=True,
    **opsi_sparkline_total,
)
kolom_metrik[1].metric(
    "Rata-rata Unit per Hari",
    f"{round(rata_rata_harian):,}".replace(",", "."),
    border=True,
    chart_data=rata_rata_bulanan,
    chart_type="area",
)
kolom_metrik[2].metric(
    "Jumlah Toko", f"{jumlah_toko:,}".replace(",", "."), border=True
)
kolom_metrik[3].metric(
    "Jumlah Kategori Produk",
    f"{jumlah_kategori:,}".replace(",", "."),
    border=True,
)
jumlah_provinsi_aktif = (
    f"{len(pilihan_state)} provinsi" if pilihan_state else "semua provinsi"
)
jumlah_kategori_aktif = (
    f"{len(pilihan_family)} kategori" if pilihan_family else "semua kategori"
)
st.caption(
    f"Filter aktif: {format_tanggal_indonesia(tanggal_awal)} - "
    f"{format_tanggal_indonesia(tanggal_akhir)} · {jumlah_provinsi_aktif} · "
    f"{jumlah_kategori_aktif}"
)

with st.expander("ℹ️ Catatan Kualitas Data", expanded=False):
    info_tanggal_aktif, _ = hitung_tanggal_aktif()
    st.markdown(
        "Mulai Terjual = tanggal pertama kategori punya penjualan di seluruh "
        "toko. Hari Kosong = hari setelahnya saat total seluruh toko = 0. "
        "Pada kebanyakan kategori di tabel, kekosongan terpanjang berawal "
        "dan berakhir tepat di batas bulan (misalnya 1 April-30 Juni 2014 "
        "dan 1 Januari-31 Mei 2015). Karena 54 toko tidak mungkin sama-sama "
        "tidak menjual satu kategori berbulan-bulan, ini diduga data tidak "
        "tercatat, bukan penjualan nol sungguhan (dugaan, belum dikonfirmasi "
        "sumber data). BOOKS adalah kasus berbeda: baru tercatat terjual "
        "sejak Oktober 2016."
    )
    st.caption(
        "Kosong Terlama = deretan hari berturut-turut terpanjang saat total "
        "kategori di seluruh toko bernilai 0. Hari kosong tunggal (misalnya "
        "1 Januari, saat banyak toko tutup) tidak otomatis berarti data hilang."
    )
    kategori_bermasalah = pilih_kategori_bermasalah(info_tanggal_aktif)
    tabel_kualitas = info_tanggal_aktif.loc[
        info_tanggal_aktif.index.isin(kategori_bermasalah),
        [
            "tanggal_aktif",
            "hari_nol_setelah_aktif",
            "kosong_terlama_hari",
            "kosong_terlama_mulai",
            "kosong_terlama_selesai",
        ],
    ].reset_index(names="Kategori")
    tabel_kualitas = tabel_kualitas.sort_values(
        ["kosong_terlama_hari", "hari_nol_setelah_aktif"],
        ascending=[False, False],
    ).rename(
        columns={
            "tanggal_aktif": "Mulai Terjual",
            "hari_nol_setelah_aktif": "Hari Kosong",
            "kosong_terlama_hari": "Kosong Terlama (hari)",
            "kosong_terlama_mulai": "Terlama Dari",
            "kosong_terlama_selesai": "Terlama Sampai",
        }
    )
    st.dataframe(
        tabel_kualitas,
        column_config={
            "Mulai Terjual": st.column_config.DateColumn(format="YYYY-MM-DD"),
            "Terlama Dari": st.column_config.DateColumn(format="YYYY-MM-DD"),
            "Terlama Sampai": st.column_config.DateColumn(format="YYYY-MM-DD"),
        },
        hide_index=True,
        width="stretch",
    )
    st.subheader("Seberapa besar dampaknya ke tren?")
    tabel_dampak = hitung_dampak_tren()
    st.dataframe(
        tabel_dampak,
        column_config={
            "Tahun": st.column_config.NumberColumn(format="%d"),
            "Rata-rata Unit/Hari (Semua)": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Rata-rata Unit/Hari (Tanpa Kategori Bermasalah)": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Porsi Kategori Bermasalah (%)": st.column_config.NumberColumn(
                format="%.2f%%"
            ),
            "Kenaikan YoY Semua (%)": st.column_config.NumberColumn(
                format="%.2f%%"
            ),
            "Kenaikan YoY Tanpa (%)": st.column_config.NumberColumn(
                format="%.2f%%"
            ),
        },
        hide_index=True,
        width="stretch",
    )
    if not tabel_dampak.empty and tabel_dampak["Porsi Kategori Bermasalah (%)"].max() <= 10:
        st.caption(
            "Kategori bermasalah hanya menyumbang porsi kecil dari total unit, "
            "sehingga kenaikan penjualan total 2013-2016 sebagian besar berasal "
            "dari kategori lain. Dampak data hilang lebih terasa pada analisis "
            "dan prediksi per kategori."
        )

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
    tanggal_tren = tren_penjualan["date"]
    nilai_tren = tren_penjualan["sales"]
    if pilihan_periode == "Bulanan":
        label_periode = [
            f"{nama_bulan_singkat[tanggal.month]} {tanggal.year}"
            for tanggal in tanggal_tren
        ]
    else:
        label_periode = [
            f"{tanggal.day} {nama_bulan_singkat[tanggal.month]} {tanggal.year}"
            for tanggal in tanggal_tren
        ]
    indeks_puncak = nilai_tren.idxmax()
    tanggal_puncak = tanggal_tren.loc[indeks_puncak]
    nilai_puncak = nilai_tren.loc[indeks_puncak]
    periode_puncak = label_periode[tren_penjualan.index.get_loc(indeks_puncak)]
    st.caption(
        f"Puncak {pilihan_periode.lower()}: {periode_puncak} "
        f"({format_ringkas(nilai_puncak)} unit)"
    )
    periode_terakhir_belum_lengkap = False
    if pilihan_periode == "Mingguan" and len(tren_penjualan) > 1:
        tanggal_akhir_minggu = tanggal_tren.iloc[-1] + pd.Timedelta(
            days=6 - tanggal_tren.iloc[-1].weekday()
        )
        periode_terakhir_belum_lengkap = (
            tanggal_akhir_terfilter.normalize() < tanggal_akhir_minggu.normalize()
        )
    elif pilihan_periode == "Bulanan" and len(tren_penjualan) > 1:
        tanggal_akhir_bulan = tanggal_tren.iloc[-1] + pd.offsets.MonthEnd(0)
        periode_terakhir_belum_lengkap = (
            tanggal_akhir_terfilter.normalize() < tanggal_akhir_bulan.normalize()
        )
    grafik_tren = px.line(
        tren_penjualan,
        x="date",
        y="sales",
        title=f"Tren Penjualan {pilihan_periode}",
        labels={"date": "Tanggal", "sales": "Total Unit Terjual"},
        color_discrete_sequence=[WARNA_UTAMA],
    )
    periode_gempa = ambil_periode_gempa()
    penanda_gempa_ditampilkan = False
    if periode_gempa is not None:
        gempa_min, gempa_maks = periode_gempa
        rentang_min = pd.Timestamp(df_terfilter["date"].min())
        rentang_maks = pd.Timestamp(df_terfilter["date"].max())
        gempa_area_min = max(gempa_min, rentang_min)
        gempa_area_maks = min(gempa_maks, rentang_maks)
        if gempa_area_min <= gempa_area_maks:
            penanda_gempa_ditampilkan = True
            grafik_tren.add_vrect(
                x0=gempa_area_min,
                x1=gempa_area_maks,
                fillcolor=WARNA_AKSEN,
                opacity=0.12,
                line_width=0,
                layer="below",
                annotation_text="Periode gempa",
                annotation_position="bottom left",
            )
    if periode_terakhir_belum_lengkap:
        x_grafik = list(grafik_tren.data[0].x)
        y_grafik = list(grafik_tren.data[0].y)
        grafik_tren.update_traces(
            line={"color": "rgba(0,0,0,0)", "width": 0},
            fill="tozeroy",
            fillcolor="rgba(15,118,110,0.15)",
            hoverinfo="skip",
            showlegend=False,
        )
        grafik_tren.add_trace(
            go.Scatter(
                x=x_grafik[:-1],
                y=y_grafik[:-1],
                mode="lines",
                line={"color": WARNA_UTAMA, "width": 2},
                hovertemplate="%{customdata}<br>%{y:,.0f} unit<extra></extra>",
                customdata=label_periode[:-1],
                showlegend=False,
            )
        )
        grafik_tren.add_trace(
            go.Scatter(
                x=x_grafik[-2:],
                y=y_grafik[-2:],
                mode="lines",
                name="Periode belum lengkap",
                line={"color": WARNA_NETRAL, "width": 2, "dash": "dash"},
                hovertemplate="%{customdata}<br>%{y:,.0f} unit<extra></extra>",
                customdata=label_periode[-2:],
            )
        )
    else:
        grafik_tren.update_traces(
            line={"color": WARNA_UTAMA, "width": 2},
            fill="tozeroy",
            fillcolor="rgba(15,118,110,0.15)",
            hovertemplate="%{customdata}<br>%{y:,.0f} unit<extra></extra>",
            customdata=label_periode,
            name="Total Unit Terjual",
        )
    grafik_tren.add_trace(
        go.Scatter(
            x=[tanggal_puncak],
            y=[nilai_puncak],
            mode="markers",
            marker={"color": WARNA_AKSEN, "size": 7},
            hovertemplate="%{customdata}<br>%{y:,.0f} unit<extra></extra>",
            customdata=[periode_puncak],
            showlegend=False,
        )
    )
    grafik_tren.add_annotation(
        x=tanggal_puncak,
        y=nilai_puncak,
        text=f"Puncak: {periode_puncak} · {format_ringkas(nilai_puncak)}",
        showarrow=True,
        arrowhead=2,
        ax=0,
        ay=-28,
        font={"color": WARNA_AKSEN},
        bgcolor="rgba(255,255,255,0.85)",
    )
    rapikan_grafik(grafik_tren)
    st.plotly_chart(
        grafik_tren, width="stretch", config={"displayModeBar": False}
    )
    st.caption(
        "Catatan: (1) Data berakhir pada 15 Agustus 2017, sehingga periode "
        "terakhir hanya berisi sebagian hari (pada tampilan mingguan hanya 2 hari) "
        "dan terlihat turun tajam. (2) Data tidak memuat tanggal 25 Desember pada "
        "setiap tahun (kemungkinan toko tutup)."
    )
    if penanda_gempa_ditampilkan:
        gempa_min, gempa_maks = periode_gempa
        st.caption(
            "Area berwarna menandai periode yang ditandai sebagai gempa Ekuador pada dataset "
            f"({format_tanggal_indonesia(gempa_min)} - "
            f"{format_tanggal_indonesia(gempa_maks)}). Lonjakan puncak berimpit dengan "
            "periode ini, tetapi dashboard hanya menunjukkan keterkaitan waktu, bukan "
            "bukti sebab-akibat."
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
    produk_terlaris_grafik["kontribusi"] = (
        produk_terlaris_grafik["sales"].div(total_penjualan).mul(100)
    )
    kontribusi_teratas = (
        produk_terlaris["sales"].sum() / total_penjualan * 100
    )
    kontribusi_teratas_teks = f"{kontribusi_teratas:.1f}".replace(".", ",")
    st.caption(
        f"{len(produk_terlaris)} kategori teratas menyumbang "
        f"{kontribusi_teratas_teks}% dari total unit pada filter ini."
    )
    kolom_grafik_produk, kolom_tabel_produk = st.columns([3, 2])
    grafik_produk = px.bar(
        produk_terlaris_grafik,
        x="sales",
        y="family",
        orientation="h",
        title=f"{jumlah_produk} Kategori Produk Terlaris",
        labels={"sales": "Total Unit Terjual", "family": "Kategori Produk"},
        color_discrete_sequence=[WARNA_UTAMA],
    )
    grafik_produk.update_traces(
        marker_color=[
            WARNA_AKSEN if indeks == produk_terlaris.index[0] else WARNA_UTAMA
            for indeks in produk_terlaris_grafik.index
        ],
        text=[
            f"{nilai:.1f}".replace(".", ",") + "%"
            for nilai in produk_terlaris_grafik["kontribusi"]
        ],
        textposition="outside",
        cliponaxis=False,
    )
    rapikan_grafik(grafik_produk)
    kolom_grafik_produk.plotly_chart(
        grafik_produk, width="stretch", config={"displayModeBar": False}
    )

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
    kontribusi_maksimum = float(tabel_produk["Kontribusi (%)"].max())
    kolom_tabel_produk.dataframe(
        tabel_produk,
        hide_index=True,
        width="stretch",
        column_config={
            "Total Unit": st.column_config.NumberColumn(format="%d"),
            "Kontribusi (%)": st.column_config.ProgressColumn(
                format="%.1f%%",
                min_value=0,
                max_value=kontribusi_maksimum,
            ),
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

    indeks_hari = (
        harian.groupby("hari_ke", observed=True)["indeks"]
        .mean()
        .reset_index()
    )
    indeks_hari["hari"] = indeks_hari["hari_ke"].map(nama_hari)
    indeks_bulan = (
        harian.groupby("bulan_ke", observed=True)["indeks"]
        .mean()
        .reset_index()
        .sort_values("bulan_ke")
    )
    indeks_bulan["bulan"] = indeks_bulan["bulan_ke"].map(singkatan_bulan)
    if not indeks_hari.empty and not indeks_bulan.empty:
        def format_indeks(nilai):
            return f"{float(nilai):.2f}".replace(".", ",")

        indeks_tanggal = (
            harian.groupby("tanggal", observed=True)["indeks"]
            .mean()
            .reset_index()
            .sort_values("tanggal")
        )

        with st.container(border=True):
            st.subheader("Pola Penjualan Kalender")
            ringkasan_hari = indeks_hari.loc[indeks_hari["indeks"].idxmax()]
            ringkasan_bulan = indeks_bulan.loc[indeks_bulan["indeks"].idxmax()]
            ringkasan_tanggal = indeks_tanggal.loc[
                indeks_tanggal["indeks"].idxmax()
            ]
            kolom_ringkasan = st.columns(3)
            kolom_ringkasan[0].metric(
                "Hari Tertinggi",
                nama_hari[int(ringkasan_hari["hari_ke"])],
                help=f"Indeks: {format_indeks(ringkasan_hari['indeks'])}",
                border=True,
            )
            kolom_ringkasan[1].metric(
                "Bulan Tertinggi",
                nama_bulan[int(ringkasan_bulan["bulan_ke"])],
                help=f"Indeks: {format_indeks(ringkasan_bulan['indeks'])}",
                border=True,
            )
            kolom_ringkasan[2].metric(
                "Tanggal Tertinggi",
                f"Tanggal {int(ringkasan_tanggal['tanggal'])}",
                help=f"Indeks: {format_indeks(ringkasan_tanggal['indeks'])}",
                border=True,
            )

            grafik_hari = px.bar(
                indeks_hari,
                x="hari",
                y="indeks",
                title="Rata-rata Indeks per Hari dalam Seminggu",
                labels={
                    "hari": "Hari",
                    "indeks": "Indeks Penjualan (1,0 = rata-rata)",
                },
                color_discrete_sequence=[WARNA_UTAMA],
            )
            grafik_hari.update_traces(
                marker_color=[
                    WARNA_UTAMA if nilai > 1.0 else WARNA_NETRAL
                    for nilai in indeks_hari["indeks"]
                ],
                text=[format_indeks(nilai) for nilai in indeks_hari["indeks"]],
                textposition="outside",
                cliponaxis=False,
            )
            grafik_hari.add_hline(
                y=1.0, line_dash="dash", line_color=WARNA_GARIS_REFERENSI
            )
            rapikan_grafik(grafik_hari)

            grafik_bulan = px.bar(
                indeks_bulan,
                x="bulan",
                y="indeks",
                title="Rata-rata Indeks per Bulan",
                labels={
                    "bulan": "Bulan",
                    "indeks": "Indeks Penjualan (1,0 = rata-rata)",
                },
                color_discrete_sequence=[WARNA_UTAMA],
            )
            grafik_bulan.update_traces(
                marker_color=[
                    WARNA_UTAMA if nilai > 1.0 else WARNA_NETRAL
                    for nilai in indeks_bulan["indeks"]
                ],
                text=[format_indeks(nilai) for nilai in indeks_bulan["indeks"]],
                textposition="outside",
                cliponaxis=False,
            )
            grafik_bulan.add_hline(
                y=1.0, line_dash="dash", line_color=WARNA_GARIS_REFERENSI
            )
            rapikan_grafik(grafik_bulan)

            grafik_tanggal = px.bar(
                indeks_tanggal,
                x="tanggal",
                y="indeks",
                title="Rata-rata Indeks per Tanggal dalam Bulan",
                labels={
                    "tanggal": "Tanggal",
                    "indeks": "Indeks Penjualan (1,0 = rata-rata)",
                },
                color_discrete_sequence=[WARNA_UTAMA],
            )
            grafik_tanggal.update_traces(
                marker_color=[
                    WARNA_UTAMA if nilai > 1.0 else WARNA_NETRAL
                    for nilai in indeks_tanggal["indeks"]
                ]
            )
            grafik_tanggal.add_hline(
                y=1.0, line_dash="dash", line_color=WARNA_GARIS_REFERENSI
            )
            rapikan_grafik(grafik_tanggal)

            kolom_hari, kolom_bulan = st.columns(2)
            kolom_hari.plotly_chart(
                grafik_hari, width="stretch", config={"displayModeBar": False}
            )
            kolom_bulan.plotly_chart(
                grafik_bulan, width="stretch", config={"displayModeBar": False}
            )
            st.plotly_chart(
                grafik_tanggal, width="stretch", config={"displayModeBar": False}
            )
            st.caption(
                "Indeks = penjualan harian dibagi rata-rata harian pada tahun yang sama, "
                "agar tidak terpengaruh kenaikan antar tahun dan data 2017 yang hanya "
                "sampai Agustus. Tanggal 25 Desember tidak ada di data."
            )

        with st.container(border=True):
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
                    if len(rasio_promo) <= 10:
                        rasio_fokus = rasio_promo.copy()
                    else:
                        rasio_fokus = pd.concat(
                            [
                                rasio_promo.nsmallest(5, "rasio"),
                                rasio_promo.nlargest(5, "rasio"),
                            ]
                        )
                    rasio_fokus = rasio_fokus.sort_values(
                        "rasio", ascending=True
                    )
                    rasio_valid = rasio_promo["rasio"].astype("float64")
                    jumlah_di_atas = int(rasio_valid.gt(1.0).sum())
                    jumlah_kategori_valid = int(len(rasio_valid))
                    median_rasio_valid = float(rasio_valid.median())
                    st.caption(
                        "Promo berasosiasi dengan penjualan lebih tinggi di "
                        f"{jumlah_di_atas} dari {jumlah_kategori_valid} kategori "
                        f"(median rasio {median_rasio_valid:.1f}".replace(".", ",")
                        + "x)."
                    )
                    grafik_promo = px.bar(
                        rasio_fokus,
                        x="rasio",
                        y="family",
                        orientation="h",
                        title="Rasio Penjualan Saat Promo vs Tanpa Promo (skala log)",
                        labels={
                            "rasio": "Rasio Penjualan",
                            "family": "Kategori Produk",
                        },
                        color_discrete_sequence=[WARNA_UTAMA],
                    )
                    grafik_promo.update_traces(
                        marker_color=[
                            WARNA_UTAMA if float(nilai) >= 1.0 else WARNA_AKSEN
                            for nilai in rasio_fokus["rasio"]
                        ],
                        text=[
                            f"{float(nilai):.1f}".replace(".", ",") + "x"
                            for nilai in rasio_fokus["rasio"]
                        ],
                        textposition="outside",
                        cliponaxis=False,
                    )
                    grafik_promo.add_vline(
                        x=1.0, line_dash="dash", line_color=WARNA_GARIS_REFERENSI
                    )
                    grafik_promo.update_xaxes(
                        type="log",
                        tickvals=[1, 2, 3, 5, 10, 20, 30],
                        ticktext=["1", "2", "3", "5", "10", "20", "30"],
                    )
                    grafik_promo.update_yaxes(dtick=1)
                    rapikan_grafik(
                        grafik_promo, tinggi=max(400, 28 * len(rasio_fokus))
                    )
                    st.plotly_chart(
                        grafik_promo, width="stretch", config={"displayModeBar": False}
                    )

                    with st.expander("Lihat semua kategori"):
                        grafik_promo_penuh = px.bar(
                            rasio_promo,
                            x="rasio",
                            y="family",
                            orientation="h",
                            title="Rasio Penjualan Saat Promo vs Tanpa Promo (skala log)",
                            labels={
                                "rasio": "Rasio Penjualan",
                                "family": "Kategori Produk",
                            },
                            color_discrete_sequence=[WARNA_UTAMA],
                        )
                        grafik_promo_penuh.add_vline(
                            x=1.0,
                            line_dash="dash",
                            line_color=WARNA_GARIS_REFERENSI,
                        )
                        grafik_promo_penuh.update_xaxes(
                            type="log",
                            tickvals=[1, 2, 3, 5, 10, 20, 30],
                            ticktext=["1", "2", "3", "5", "10", "20", "30"],
                        )
                        grafik_promo_penuh.update_yaxes(dtick=1)
                        rapikan_grafik(
                            grafik_promo_penuh,
                            tinggi=max(400, 28 * len(rasio_promo)),
                        )
                        st.plotly_chart(
                            grafik_promo_penuh,
                            width="stretch",
                            config={"displayModeBar": False},
                        )
                        tabel_rasio = rasio_promo[["family", "rasio"]].rename(
                            columns={"family": "Kategori", "rasio": "Rasio Promo"}
                        )
                        st.dataframe(
                            tabel_rasio,
                            hide_index=True,
                            width="stretch",
                            column_config={
                                "Rasio Promo": st.column_config.NumberColumn(
                                    format="%.2f"
                                )
                            },
                        )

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