import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import ALL_FEATURES, build_features
from src.portable_xgb import PortableXGBRegressor  # noqa: F401 — wajib ter-import untuk joblib XGBoost

WARNA_UTAMA = "#0F766E"
WARNA_AKSEN = "#F59E0B"
WARNA_NETRAL = "#94A3B8"

TRAIN_PATH = ROOT_DIR / "data" / "processed" / "train_clean.parquet"
TEST_PATH = ROOT_DIR / "data" / "processed" / "test_clean.parquet"
XGB_MODEL_PATH = ROOT_DIR / "models" / "final_xgb_noclosed.joblib"
HGB_MODEL_PATH = ROOT_DIR / "models" / "final_hgb_noclosed.joblib"
EVAL_DIR = ROOT_DIR / "reports" / "model_eval_v2"
REPORTS_DIR = ROOT_DIR / "reports"

st.set_page_config(
    page_title="Prediksi Penjualan (16 Hari)",
    page_icon="🔮",
    layout="wide",
)


def format_id(angka: float, desimal: int = 0) -> str:
    fmt = f"{float(angka):,.{desimal}f}"
    return fmt.replace(",", "_").replace(".", ",").replace("_", ".")


def rapikan_grafik(fig, tinggi: int = 430):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title={"x": 0, "xanchor": "left", "font": {"size": 18}},
        margin={"l": 12, "r": 12, "t": 48, "b": 12},
        hovermode="x unified",
        font={"family": "sans-serif", "color": "#1F2937"},
        separators=",.",
        height=tinggi,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor="#E5E7EB", gridwidth=0.6, zeroline=False, automargin=True)
    return fig


@st.cache_resource(show_spinner="Memuat model final (XGBoost + HistGB)...")
def load_final_models():
    xgb_model = joblib.load(XGB_MODEL_PATH)
    hgb_model = joblib.load(HGB_MODEL_PATH)
    return xgb_model, hgb_model


@st.cache_data(show_spinner="Menyiapkan data riwayat terbaru & periode prediksi...")
def load_recent_and_test():
    # Ambil riwayat mulai Mei 2017 (cukup untuk lag maks 56 hari & hemat RAM Streamlit Cloud)
    train_df = pd.read_parquet(TRAIN_PATH)
    train_recent = train_df.loc[train_df["date"] >= "2017-05-01"].copy()
    test_df = pd.read_parquet(TEST_PATH)

    stores_meta = (
        train_recent[["store_nbr", "city", "state", "type", "cluster"]]
        .drop_duplicates(subset=["store_nbr"])
        .sort_values("store_nbr")
        .reset_index(drop=True)
    )
    families = sorted(train_recent["family"].astype(str).unique().tolist())
    return train_recent, test_df, stores_meta, families


def predict_single_series(
    train_recent: pd.DataFrame,
    test_df: pd.DataFrame,
    store_nbr: int,
    family: str,
    promo_multiplier: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Jalankan live inference model final Blend 50/50 untuk 1 pasangan (toko, kategori)."""
    tr_sub = train_recent[
        (train_recent["store_nbr"] == store_nbr)
        & (train_recent["family"].astype(str) == family)
    ].copy()
    te_sub = test_df[
        (test_df["store_nbr"] == store_nbr)
        & (test_df["family"].astype(str) == family)
    ].copy()

    # Terapkan simulasi skenario promosi pada periode test (16–31 Agu 2017)
    te_sub["onpromotion_asli"] = te_sub["onpromotion"].astype(int)
    if promo_multiplier != 1.0:
        te_sub["onpromotion"] = np.rint(te_sub["onpromotion"] * promo_multiplier).astype("int16")

    combined = pd.concat([tr_sub, te_sub.assign(sales=np.nan)], ignore_index=True)
    feat_df = build_features(combined, horizon=16)

    test_start = te_sub["date"].min()
    test_feat = feat_df.loc[feat_df["date"] >= test_start].sort_values("date").reset_index(drop=True)
    hist_df = tr_sub.sort_values("date").reset_index(drop=True)

    xgb_model, hgb_model = load_final_models()
    X_test = test_feat[ALL_FEATURES]

    pred_xgb = np.clip(xgb_model.predict(X_test), 0.0, None)
    pred_hgb = np.clip(hgb_model.predict(X_test), 0.0, None)
    pred_blend = 0.5 * pred_xgb + 0.5 * pred_hgb

    result = test_feat[["id", "date", "store_nbr", "family", "onpromotion", "is_holiday", "is_payday"]].copy()
    result["pred_xgb"] = pred_xgb
    result["pred_hgb"] = pred_hgb
    result["pred_final"] = pred_blend
    return hist_df, result


st.title("🔮 Prediksi Penjualan UMKM (Horizon 16 Hari)")
st.markdown(
    "Halaman inferensi langsung menggunakan **Model Final Blend 50/50 (`XGBoost Tuned` + `HistGradientBoosting`)** "
    "yang dilatih tanpa hari toko tutup (`WAPE Holdout 13,57%`, `RMSLE 0,3923`)."
)

if not XGB_MODEL_PATH.exists() or not HGB_MODEL_PATH.exists():
    st.error("File model final (`models/final_xgb_noclosed.joblib` & `models/final_hgb_noclosed.joblib`) tidak ditemukan.")
    st.stop()

train_recent, test_df, stores_meta, families = load_recent_and_test()

tab_pred, tab_eval = st.tabs(
    ["🔮 Prediksi & Simulasi Promo", "📊 Evaluasi & Perbandingan Model"]
)

with tab_pred:
    # Sidebar / kontrol pilihan toko, kategori & simulasi promo
    st.sidebar.header("⚙️ Pengaturan Prediksi")

    store_labels = {
        int(row["store_nbr"]): f"Toko {int(row['store_nbr'])} — {row['city']} (Tipe {row['type']})"
        for _, row in stores_meta.iterrows()
    }
    store_ids = list(store_labels.keys())
    selected_store = st.sidebar.selectbox(
        "Pilih Toko",
        options=store_ids,
        index=0,
        format_func=lambda sid: store_labels[sid],
    )

    default_fam_idx = families.index("GROCERY I") if "GROCERY I" in families else 0
    selected_family = st.sidebar.selectbox(
        "Pilih Kategori Produk",
        options=families,
        index=default_fam_idx,
    )

    promo_pct = st.sidebar.slider(
        "Simulasi Skenario Promo (% dari rencana awal)",
        min_value=0,
        max_value=200,
        value=100,
        step=10,
        help="100% = sesuai data rencana promosi test_clean.parquet. Geser untuk menyimulasikan dampak kenaikan/penurunan promo.",
    )
    promo_mult = promo_pct / 100.0

    hist_days = st.sidebar.slider(
        "Tampilkan Riwayat Aktual (hari terakhir)",
        min_value=16,
        max_value=60,
        value=45,
        step=5,
    )

    # Catatan khusus berdasarkan error analysis Grace (ML Engineer 2)
    if selected_family == "SCHOOL AND OFFICE SUPPLIES":
        st.warning(
            "⚠️ **Catatan Model (`SCHOOL AND OFFICE SUPPLIES`):** Berdasarkan evaluasi holdout, kategori ini memiliki "
            "lonjakan musiman sangat tajam pada akhir Agustus (tahun ajaran baru) sehingga prediksi cenderung lebih konservatif "
            "(underprediction). Disarankan menambahkan buffer stok tambahan."
        )
    if selected_store in (18, 25):
        st.info(
            f"ℹ️ **Info Toko {selected_store}:** Toko ini sempat tutup sementara pada Agu–Sep 2016. Model final sudah dilatih "
            "tanpa hari toko tutup agar prediksi tetap akurat pada kondisi operasional normal."
        )

    # Jalankan inferensi baseline (100%) dan skenario (jika slider != 100%)
    hist_df, pred_base = predict_single_series(train_recent, test_df, selected_store, selected_family, 1.0)
    if promo_pct != 100:
        _, pred_df = predict_single_series(train_recent, test_df, selected_store, selected_family, promo_mult)
    else:
        pred_df = pred_base

    # KPI ringkasan 16 hari ke depan vs 16 hari sebelumnya
    total_pred_16d = float(pred_df["pred_final"].sum())
    avg_pred_day = float(pred_df["pred_final"].mean())
    peak_row = pred_df.loc[pred_df["pred_final"].idxmax()]
    prev_16d_total = float(hist_df.tail(16)["sales"].sum())
    delta_vs_prev = ((total_pred_16d - prev_16d_total) / prev_16d_total * 100.0) if prev_16d_total > 0 else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Total Prediksi (16 Hari)",
        f"{format_id(total_pred_16d, 0)} unit",
        f"{delta_vs_prev:+.1f}% vs 16 hari sebelumnya".replace(".", ","),
        border=True,
    )
    c2.metric(
        "Rata-rata Prediksi / Hari",
        f"{format_id(avg_pred_day, 1)} unit",
        f"Skenario promo: {promo_pct}%",
        border=True,
    )
    c3.metric(
        "Hari Puncak Prediksi",
        pd.Timestamp(peak_row["date"]).strftime("%d %b %Y"),
        f"{format_id(peak_row['pred_final'], 0)} unit",
        border=True,
    )
    if promo_pct != 100:
        base_tot = float(pred_base["pred_final"].sum())
        diff_promo = total_pred_16d - base_tot
        c4.metric(
            "Dampak Simulasi Promo",
            f"{diff_promo:+,.0f} unit".replace(",", "."),
            f"Baseline promo 100%: {format_id(base_tot, 0)}",
            border=True,
        )
    else:
        c4.metric(
            "Total Item Promo (16 Hari)",
            f"{format_id(pred_df['onpromotion'].sum(), 0)} item",
            f"Rata-rata {format_id(pred_df['onpromotion'].mean(), 1)}/hari",
            border=True,
        )

    # Grafik garis Aktual (N hari terakhir) + Prediksi 16 hari
    hist_plot = hist_df.tail(hist_days)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_plot["date"],
            y=hist_plot["sales"],
            mode="lines+markers",
            name="Penjualan Aktual",
            line={"color": WARNA_UTAMA, "width": 2.2},
            marker={"size": 4},
            hovertemplate="%{x|%d %b %Y}<br>Aktual: %{y:,.1f} unit<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pred_df["date"],
            y=pred_df["pred_final"],
            mode="lines+markers",
            name=f"Prediksi Blend Final (Promo {promo_pct}%)",
            line={"color": WARNA_AKSEN, "width": 2.6},
            marker={"size": 6},
            hovertemplate="%{x|%d %b %Y}<br>Prediksi Final: %{y:,.1f} unit<extra></extra>",
        )
    )
    if promo_pct != 100:
        fig.add_trace(
            go.Scatter(
                x=pred_base["date"],
                y=pred_base["pred_final"],
                mode="lines",
                name="Prediksi Baseline (Promo 100%)",
                line={"color": WARNA_NETRAL, "width": 1.8, "dash": "dash"},
                hovertemplate="%{x|%d %b %Y}<br>Baseline 100%: %{y:,.1f} unit<extra></extra>",
            )
        )

    fig.add_vline(
        x=pd.Timestamp("2017-08-15 12:00:00"),
        line_dash="dot",
        line_color="#64748B",
    )
    fig.update_layout(
        title=f"Riwayat Aktual & Prediksi 16 Hari — Toko {selected_store} | {selected_family}",
        xaxis_title="Tanggal",
        yaxis_title="Unit Terjual",
    )
    rapikan_grafik(fig)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    # Tabel detail + tombol Download CSV
    st.subheader("📋 Detail Prediksi Harian (16–31 Agustus 2017)")
    tabel = pred_df.copy()
    tabel["Hari"] = pd.to_datetime(tabel["date"]).dt.day_name().map(
        {
            "Monday": "Senin",
            "Tuesday": "Selasa",
            "Wednesday": "Rabu",
            "Thursday": "Kamis",
            "Friday": "Jumat",
            "Saturday": "Sabtu",
            "Sunday": "Minggu",
        }
    )
    tabel_tampil = tabel[
        ["date", "Hari", "onpromotion", "is_payday", "is_holiday", "pred_xgb", "pred_hgb", "pred_final"]
    ].rename(
        columns={
            "date": "Tanggal",
            "onpromotion": "Jml Promo",
            "is_payday": "Gajian",
            "is_holiday": "Libur",
            "pred_xgb": "Prediksi XGBoost",
            "pred_hgb": "Prediksi HistGB",
            "pred_final": "Prediksi Final (50/50)",
        }
    )
    st.dataframe(
        tabel_tampil,
        hide_index=True,
        width="stretch",
        column_config={
            "Tanggal": st.column_config.DateColumn(format="YYYY-MM-DD"),
            "Prediksi XGBoost": st.column_config.NumberColumn(format="%.1f"),
            "Prediksi HistGB": st.column_config.NumberColumn(format="%.1f"),
            "Prediksi Final (50/50)": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    csv_bytes = tabel_tampil.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Hasil Prediksi (CSV)",
        data=csv_bytes,
        file_name=f"prediksi_toko{selected_store}_{selected_family.replace('/', '_').replace(' ', '_')}.csv",
        mime="text/csv",
    )

with tab_eval:
    st.subheader("Perbandingan Performa Model (Evaluasi Holdout & Backtesting)")
    st.markdown(
        "Evaluasi independen dilakukan oleh **ML Engineer 2 (Grace)** pada 5 fold validasi kronologis dan jendela "
        "**Holdout (1–15 Agustus 2017)** yang tidak pernah disentuh saat tuning."
    )

    # Ringkasan Holdout resmi (sesuai README Bagian 4)
    holdout_summary = pd.DataFrame(
        [
            {"Model": "Blend 50/50 XGBoost + HistGB (Tanpa Hari Tutup) — FINAL", "Holdout WAPE (%)": 13.57, "Holdout RMSLE": 0.3923},
            {"Model": "XGBoost Tuned (ML Eng 1)", "Holdout WAPE (%)": 13.69, "Holdout RMSLE": 0.3957},
            {"Model": "Blend 50/50 (Dengan Hari Tutup)", "Holdout WAPE (%)": 13.83, "Holdout RMSLE": 0.3953},
            {"Model": "HistGradientBoosting", "Holdout WAPE (%)": 14.47, "Holdout RMSLE": 0.4020},
            {"Model": "Random Forest Tuned (ML Eng 1)", "Holdout WAPE (%)": 15.75, "Holdout RMSLE": 0.4250},
            {"Model": "Baseline 4W Same-Weekday MA", "Holdout WAPE (%)": 19.02, "Holdout RMSLE": 0.5567},
            {"Model": "Ridge Regression Log-Log (ML Eng 1)", "Holdout WAPE (%)": 19.56, "Holdout RMSLE": 0.5305},
            {"Model": "Baseline Seasonal Naive (Lag-21)", "Holdout WAPE (%)": 20.06, "Holdout RMSLE": 0.6371},
        ]
    )
    st.dataframe(
        holdout_summary,
        hide_index=True,
        width="stretch",
        column_config={
            "Holdout WAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Holdout RMSLE": st.column_config.NumberColumn(format="%.4f"),
        },
    )

    col_a, col_b = st.columns(2)
    eval_plot = EVAL_DIR / "evaluation_plots_v2.png"
    fi_plot = REPORTS_DIR / "fig_xgb_feature_importance.png"
    with col_a:
        if eval_plot.exists():
            st.markdown("#### Grafik Evaluasi & Error Analysis (ML Eng 2)")
            st.image(str(eval_plot), width="stretch")
    with col_b:
        if fi_plot.exists():
            st.markdown("#### Top 15 Feature Importance — XGBoost Tuned")
            st.image(str(fi_plot), width="stretch")

    comp_csv = EVAL_DIR / "model_comparison_v2.csv"
    if comp_csv.exists():
        with st.expander("📄 Lihat Tabel Pooled Backtesting Lengkap (`model_comparison_v2.csv`)"):
            comp_df = pd.read_csv(comp_csv)
            st.dataframe(comp_df, hide_index=True, width="stretch")
