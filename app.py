"""Aplikasi Streamlit: Prediksi Permintaan Produk Coffee Shop (Capstone DSGA).

Alur:
  notebook Capstone (tahap Assess) -> folder artifacts/ (model terbaik, fitur, riwayat penjualan harian)
  -> aplikasi ini memuat model dan memprediksi penjualan N hari ke depan per cabang dan produk.

Jika folder artifacts/ belum ada, aplikasi berjalan dalam MODE DEMO
memakai data dan model dummy supaya tampilan bisa langsung dicoba.

Tampilan: tema glassmorphism (kartu kaca buram di atas latar gradasi espresso).
"""
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

ARTIFACT_DIR = Path("artifacts")

# Nama kolom mengikuti tabel daily_product_sales di notebook Capstone
DATE_COL = "transaction_date"
STORE_COL = "store_location"
PROD_COL = "product_detail"
TARGET_COL = "sales"

DEFAULT_FEATURES = [
    "day", "day_of_week", "month", "week_of_year",
    "lag_1", "lag_7", "lag_14", "rolling_mean_7", "rolling_mean_14",
]
MIN_HISTORY = 14  # fitur lag_14 dan rolling_mean_14 butuh minimal 14 hari riwayat

# Palet tema
CREAM = "#f6ede4"
AMBER = "#f2b366"
MUTED = "#cdbba8"
GRID = "rgba(255,255,255,0.08)"

st.set_page_config(page_title="Prediksi Permintaan Coffee Shop", page_icon="☕", layout="wide")


# ---------------------------------------------------------------------------
# Tema glassmorphism
# ---------------------------------------------------------------------------
GLASS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600&display=swap');

:root {
    --glass-bg: rgba(255, 255, 255, 0.08);
    --glass-bg-strong: rgba(255, 255, 255, 0.13);
    --glass-border: rgba(255, 255, 255, 0.20);
    --glass-shadow: 0 8px 32px rgba(0, 0, 0, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.22);
    --amber: #f2b366;
    --cream: #f6ede4;
    --muted: #cdbba8;
}

html, body, [class*="st-"], .stApp {
    font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
}

/* Latar: gradasi espresso dengan "cahaya" berwarna di belakang kaca */
.stApp {
    background:
        radial-gradient(circle at 12% 8%,  rgba(242, 179, 102, 0.55) 0%, transparent 34%),
        radial-gradient(circle at 88% 14%, rgba(214, 106, 134, 0.42) 0%, transparent 36%),
        radial-gradient(circle at 78% 90%, rgba(63, 143, 139, 0.45) 0%, transparent 38%),
        radial-gradient(circle at 8% 88%,  rgba(140, 82, 52, 0.55) 0%, transparent 36%),
        linear-gradient(160deg, #1b1210 0%, #2b1a17 55%, #1a1014 100%);
    background-attachment: fixed;
    color: var(--cream);
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1200px; }

/* Rumus kaca yang dipakai berulang */
.hero,
[data-testid="stMetric"],
[data-testid="stAlert"],
[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"],
[data-testid="stDataFrame"],
[data-testid="stExpander"] details,
[data-testid="stSidebar"] > div:first-child {
    background: var(--glass-bg);
    backdrop-filter: blur(18px) saturate(150%);
    -webkit-backdrop-filter: blur(18px) saturate(150%);
    border: 1px solid var(--glass-border);
    border-radius: 22px;
    box-shadow: var(--glass-shadow);
}

/* Hero */
.hero { padding: 1.6rem 1.9rem; margin-bottom: 1.2rem; }
.hero h1 {
    font-family: 'Fraunces', serif;
    font-weight: 700;
    font-size: 2.2rem;
    line-height: 1.15;
    margin: 0 0 0.5rem 0;
    padding: 0;
    color: var(--cream);
    text-shadow: 0 2px 18px rgba(0, 0, 0, 0.35);
}
.hero p { margin: 0; color: var(--muted); max-width: 70ch; line-height: 1.6; }

/* Sidebar */
[data-testid="stSidebar"] { background: transparent; }
[data-testid="stSidebar"] > div:first-child {
    margin: 0.8rem 0 0.8rem 0.8rem;
    border-radius: 24px;
}
[data-testid="stSidebar"] h2 { font-family: 'Fraunces', serif; color: var(--cream); }

/* Input */
[data-baseweb="select"] > div {
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid var(--glass-border);
    border-radius: 14px;
}
[data-baseweb="popover"] > div, [data-baseweb="menu"] {
    background: rgba(36, 25, 21, 0.92);
    backdrop-filter: blur(16px);
    border: 1px solid var(--glass-border);
    border-radius: 14px;
}

/* Kartu metrik */
[data-testid="stMetric"] { padding: 1.1rem 1.3rem; }
[data-testid="stMetricLabel"] p { color: var(--muted); font-weight: 500; }
[data-testid="stMetricValue"] {
    font-family: 'Fraunces', serif;
    font-weight: 700;
    color: var(--cream);
}

/* Tab berbentuk pil kaca */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    padding: 5px;
    width: fit-content;
    background: var(--glass-bg);
    backdrop-filter: blur(14px);
    border: 1px solid var(--glass-border);
    border-radius: 999px;
    box-shadow: var(--glass-shadow);
}
.stTabs [data-baseweb="tab"] {
    height: 2.4rem;
    padding: 0 1.2rem;
    border-radius: 999px;
    color: var(--muted);
    background: transparent;
}
.stTabs [aria-selected="true"] { color: #2a1a10; font-weight: 600; }
.stTabs [data-baseweb="tab-highlight"] {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(135deg, #f7c98b, #e8954f);
    z-index: -1;
}
.stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.2rem; }

/* Subjudul */
h2, h3 { font-family: 'Fraunces', serif; color: var(--cream); }

/* Grafik dan tabel */
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] { padding: 1rem 0.8rem; }
[data-testid="stDataFrame"] { padding: 0.4rem; overflow: hidden; }
[data-testid="stExpander"] details { padding: 0.2rem 0.6rem; }

/* Tombol unduh */
.stDownloadButton button {
    background: rgba(242, 179, 102, 0.16);
    color: var(--cream);
    border: 1px solid rgba(242, 179, 102, 0.55);
    border-radius: 14px;
    padding: 0.55rem 1.2rem;
    backdrop-filter: blur(12px);
    transition: background 0.2s ease, transform 0.2s ease;
}
.stDownloadButton button:hover {
    background: rgba(242, 179, 102, 0.32);
    border-color: var(--amber);
    color: #fff;
}
.stDownloadButton button:focus-visible { outline: 2px solid var(--amber); outline-offset: 2px; }

@media (max-width: 640px) {
    .hero { padding: 1.2rem; }
    .hero h1 { font-size: 1.6rem; }
}
@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; }
}
</style>
"""
st.markdown(GLASS_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Grafik Altair bertema transparan (agar kaca di belakangnya terlihat)
# ---------------------------------------------------------------------------
def style_chart(chart, height=300):
    return (
        chart.properties(height=height, background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            gridColor=GRID, domainColor="rgba(255,255,255,0.25)", tickColor="rgba(255,255,255,0.25)",
            labelColor=MUTED, titleColor=MUTED, labelFontSize=12,
        )
        .configure_legend(labelColor=CREAM, labelFontSize=12, orient="top", title=None)
    )


def forecast_chart(actual, pred):
    """Garis aktual (krem) menyambung ke garis prediksi (amber putus-putus)."""
    a = pd.DataFrame({"Tanggal": actual.index, "Unit": actual.values, "Seri": "Aktual"})
    p = pd.DataFrame({"Tanggal": pred.index, "Unit": pred.values, "Seri": "Prediksi"})
    link = a.tail(1).assign(Seri="Prediksi")  # titik sambung
    data = pd.concat([a, link, p], ignore_index=True)
    chart = alt.Chart(data).mark_line(strokeWidth=2.6, interpolate="monotone").encode(
        x=alt.X("Tanggal:T", title=None),
        y=alt.Y("Unit:Q", title="Unit terjual"),
        color=alt.Color("Seri:N", scale=alt.Scale(domain=["Aktual", "Prediksi"], range=[CREAM, AMBER])),
        strokeDash=alt.condition(alt.datum.Seri == "Prediksi", alt.value([7, 4]), alt.value([0])),
        tooltip=["Tanggal:T", "Seri:N", alt.Tooltip("Unit:Q", format=".1f")],
    )
    return style_chart(chart, 320)


def area_chart(series):
    data = series.rename("Unit").reset_index().rename(columns={DATE_COL: "Tanggal"})
    gradient = alt.Gradient(
        gradient="linear",
        stops=[alt.GradientStop(color="rgba(242,179,102,0.50)", offset=0),
               alt.GradientStop(color="rgba(242,179,102,0.0)", offset=1)],
        x1=1, x2=1, y1=1, y2=0,
    )
    chart = alt.Chart(data).mark_area(
        line={"color": AMBER, "strokeWidth": 2.2}, color=gradient, interpolate="monotone",
    ).encode(
        x=alt.X("Tanggal:T", title=None),
        y=alt.Y("Unit:Q", title="Unit terjual"),
        tooltip=["Tanggal:T", alt.Tooltip("Unit:Q", format=".0f")],
    )
    return style_chart(chart, 280)


def top_bar_chart(top):
    data = top.rename("Unit").reset_index()
    chart = alt.Chart(data).mark_bar(
        cornerRadiusTopRight=8, cornerRadiusBottomRight=8, color=AMBER, opacity=0.85,
    ).encode(
        y=alt.Y(f"{PROD_COL}:N", sort="-x", title=None),
        x=alt.X("Unit:Q", title="Total unit terjual"),
        tooltip=[alt.Tooltip(f"{PROD_COL}:N", title="Produk"), alt.Tooltip("Unit:Q", format=",.0f")],
    )
    return style_chart(chart, 340)


# ---------------------------------------------------------------------------
# Data dan model dummy untuk MODE DEMO (logika fitur sama dengan notebook)
# ---------------------------------------------------------------------------
def make_dummy_history(start="2023-01-01", days=181, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    stores = ["Astoria", "Hell's Kitchen", "Lower Manhattan"]
    base = {"Latte": 6, "Americano": 4, "Croissant": 3, "Cold Brew": 3, "Cappuccino": 5}
    trend = np.linspace(1.0, 1.8, days)
    frames = []
    for s in stores:
        for p, b in base.items():
            frames.append(pd.DataFrame({
                DATE_COL: dates, STORE_COL: s, PROD_COL: p,
                TARGET_COL: rng.poisson(b * trend).astype(float),
            }))
    return pd.concat(frames, ignore_index=True)


def build_training_frame(df):
    df = df.sort_values([STORE_COL, PROD_COL, DATE_COL]).copy()
    g = df.groupby([STORE_COL, PROD_COL])[TARGET_COL]
    df["day"] = df[DATE_COL].dt.day
    df["day_of_week"] = df[DATE_COL].dt.dayofweek
    df["month"] = df[DATE_COL].dt.month
    df["week_of_year"] = df[DATE_COL].dt.isocalendar().week.astype(int)
    df["lag_1"] = g.shift(1)
    df["lag_7"] = g.shift(7)
    df["lag_14"] = g.shift(14)
    df["rolling_mean_7"] = g.transform(lambda x: x.shift(1).rolling(7).mean())
    df["rolling_mean_14"] = g.transform(lambda x: x.shift(1).rolling(14).mean())
    return df.dropna(subset=DEFAULT_FEATURES).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Memuat model dan data
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def load_artifacts():
    model_path = ARTIFACT_DIR / "best_model.pkl"
    if model_path.exists():
        history_path = ARTIFACT_DIR / "history.csv"
        if not history_path.exists():
            return {"error": "File artifacts/history.csv tidak ditemukan. "
                             "Riwayat penjualan harian dibutuhkan untuk menghitung fitur lag."}
        model = joblib.load(model_path)
        features_path = ARTIFACT_DIR / "features.pkl"
        features = joblib.load(features_path) if features_path.exists() else DEFAULT_FEATURES
        meta_path = ARTIFACT_DIR / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        history = pd.read_csv(history_path, parse_dates=[DATE_COL])
        demo = False
    else:
        history = make_dummy_history()
        data = build_training_frame(history)
        features = DEFAULT_FEATURES
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(data[features], data[TARGET_COL])
        meta = {"best_model": "Random Forest (DEMO)"}
        demo = True

    return {"error": None, "model": model, "features": list(features), "meta": meta,
            "history": history, "demo": demo}


def forecast(art, store, product, horizon):
    """Prediksi rekursif: hasil prediksi hari ke-t dipakai sebagai lag untuk hari ke-(t+1)."""
    hist = art["history"]
    s = hist[(hist[STORE_COL] == store) & (hist[PROD_COL] == product)].sort_values(DATE_COL)
    values = s[TARGET_COL].astype(float).tolist()
    if len(values) < MIN_HISTORY:
        raise ValueError(f"Riwayat penjualan produk ini kurang dari {MIN_HISTORY} hari.")
    last_date = s[DATE_COL].max()

    rows = []
    for i in range(1, horizon + 1):
        d = last_date + pd.Timedelta(days=i)
        feat = {
            "day": d.day,
            "day_of_week": d.day_of_week,
            "month": d.month,
            "week_of_year": int(d.isocalendar().week),
            "lag_1": values[-1],
            "lag_7": values[-7],
            "lag_14": values[-14],
            "rolling_mean_7": float(np.mean(values[-7:])),
            "rolling_mean_14": float(np.mean(values[-14:])),
        }
        missing = [f for f in art["features"] if f not in feat]
        if missing:
            raise ValueError(f"Fitur model belum didukung aplikasi: {missing}. "
                             "Tambahkan perhitungannya di fungsi forecast().")
        X = pd.DataFrame([feat])[art["features"]]
        pred = float(max(art["model"].predict(X)[0], 0.0))
        values.append(pred)
        rows.append({"Tanggal": d, "Prediksi": pred})
    return s, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tampilan
# ---------------------------------------------------------------------------
art = load_artifacts()
if art["error"]:
    st.error(art["error"])
    st.stop()

history = art["history"]
last_date = history[DATE_COL].max()

st.markdown(
    """
    <div class="hero">
        <h1>☕ Prediksi Permintaan Produk Coffee Shop</h1>
        <p>Capstone Project Data Science &amp; Generative AI. Membantu pemilik usaha merencanakan stok
        berdasarkan pola penjualan historis.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
if art["demo"]:
    st.warning("MODE DEMO: memakai data dan model dummy. Letakkan folder `artifacts/` hasil notebook "
               "Capstone di samping `app.py` untuk memakai model asli.")

with st.sidebar:
    st.header("Pengaturan prediksi")
    store = st.selectbox("Cabang", sorted(history[STORE_COL].unique()))
    product = st.selectbox("Produk", sorted(history[PROD_COL].unique()))
    horizon = st.slider("Prediksi berapa hari ke depan?", min_value=1, max_value=14, value=7)
    st.caption(f"Data historis sampai {last_date:%d-%m-%Y}.")

tab_pred, tab_hist, tab_model = st.tabs(["Prediksi", "Data historis", "Tentang model"])

with tab_pred:
    try:
        hist_series, fc = forecast(art, store, product, horizon)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Total {horizon} hari", f"{fc['Prediksi'].sum():,.0f} unit")
    c2.metric("Rata-rata per hari", f"{fc['Prediksi'].mean():,.1f} unit")
    peak = fc.loc[fc["Prediksi"].idxmax()]
    c3.metric("Hari puncak", f"{peak['Tanggal']:%d-%m}", f"{peak['Prediksi']:,.1f} unit")

    tail = hist_series.tail(30).set_index(DATE_COL)[TARGET_COL]
    pred = fc.set_index("Tanggal")["Prediksi"]
    st.subheader(f"{product} - {store}")
    st.altair_chart(forecast_chart(tail, pred), width="stretch", theme=None)

    table = fc.copy()
    table["Tanggal"] = table["Tanggal"].dt.strftime("%d-%m-%Y")
    table["Prediksi"] = table["Prediksi"].round(1)
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button("Unduh hasil prediksi (CSV)", table.to_csv(index=False).encode("utf-8"),
                       file_name=f"prediksi_{product}_{store}.csv".replace(" ", "_"), mime="text/csv")

with tab_hist:
    st.subheader(f"10 produk terlaris - {store}")
    top = (history[history[STORE_COL] == store].groupby(PROD_COL)[TARGET_COL].sum()
           .sort_values(ascending=False).head(10))
    st.altair_chart(top_bar_chart(top), width="stretch", theme=None)

    st.subheader(f"Tren harian {product} - {store} (90 hari terakhir)")
    daily = (history[(history[STORE_COL] == store) & (history[PROD_COL] == product)]
             .sort_values(DATE_COL).tail(90).set_index(DATE_COL)[TARGET_COL])
    st.altair_chart(area_chart(daily), width="stretch", theme=None)

    with st.expander("Lihat data mentah"):
        st.dataframe(history.sort_values(DATE_COL, ascending=False).head(200),
                     width="stretch", hide_index=True)

with tab_model:
    st.subheader("Model yang digunakan")
    st.write(f"**Model terbaik:** {art['meta'].get('best_model', 'tidak diketahui')}")
    metrics = art["meta"].get("metrics")
    if metrics:
        st.write("Hasil evaluasi pada data uji:")
        st.dataframe(pd.DataFrame(metrics).round(3), width="stretch", hide_index=True)
    st.write("**Fitur yang dipakai:** " + ", ".join(art["features"]))
    st.info("Prediksi dibuat secara rekursif: hasil prediksi hari ini menjadi masukan (lag) untuk hari "
            "berikutnya, sehingga akurasi cenderung menurun untuk horizon yang makin jauh. "
            "Model belum memperhitungkan faktor eksternal seperti cuaca, promo, atau hari libur.")