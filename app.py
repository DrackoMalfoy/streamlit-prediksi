"""Aplikasi Streamlit: Prediksi Permintaan Produk Coffee Shop (Capstone DSGA).

Alur:
  notebook Capstone (tahap Assess) -> folder artifacts/ (model terbaik, fitur, riwayat penjualan harian)
  -> aplikasi ini memuat model dan memprediksi penjualan N hari ke depan per cabang dan produk.

Jika folder artifacts/ belum ada, aplikasi berjalan dalam MODE DEMO
memakai data dan model dummy supaya tampilan bisa langsung dicoba.

Tampilan: tema aurora (kaca putih di atas gradasi lilac, peach, dan mint).
"""
import html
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

# Palet tema aurora
INK = "#2f3844"
MUTED = "#65707d"
VIOLET = "#5d7690"
CORAL = "#b87565"
GRID = "rgba(47,56,68,0.09)"

st.set_page_config(page_title="Prediksi Permintaan Coffee Shop", page_icon="☕", layout="wide")


# ---------------------------------------------------------------------------
# Tema aurora: kaca putih di atas gradasi lilac, peach, dan mint
# Font hanya dipasang pada teks, agar font ikon bawaan Streamlit tidak tertimpa.
# ---------------------------------------------------------------------------
GLASS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=Figtree:wght@400;500;600&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 8% 4%,   #d5dae6 0%, transparent 46%),
        radial-gradient(ellipse at 96% 10%, #ecdfd6 0%, transparent 44%),
        radial-gradient(ellipse at 82% 96%, #d2e2da 0%, transparent 48%),
        radial-gradient(ellipse at 4% 92%,  #e7dce0 0%, transparent 42%),
        #f1f2f3;
    background-attachment: fixed;
}
.stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp li {
    font-family: 'Figtree', system-ui, sans-serif;
}
.stApp h1, .stApp h2, .stApp h3, .kpi b {
    font-family: 'Bricolage Grotesque', 'Figtree', system-ui, sans-serif;
    color: #2f3844;
    letter-spacing: -0.015em;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1120px; padding-top: 3.5rem; }

/* Judul langsung di atas latar, tanpa kotak */
.title h1 { font-size: clamp(2rem, 5vw, 3.2rem); font-weight: 800; line-height: 1.05; margin: 0; padding: 0; }
.title p { color: #65707d; margin: 0.7rem 0 1.2rem; max-width: 62ch; line-height: 1.6; }

/* Satu rumus kaca */
.st-key-controls, .kpi, .st-key-chart, .st-key-top, .st-key-trend,
[data-testid="stExpander"] details, [data-testid="stAlertContainer"] {
    background: rgba(255, 255, 255, 0.52);
    backdrop-filter: blur(22px) saturate(170%);
    -webkit-backdrop-filter: blur(22px) saturate(170%);
    border: 1px solid rgba(255, 255, 255, 0.9);
    border-radius: 24px;
    box-shadow: 0 14px 40px rgba(55, 68, 85, 0.12);
}
.st-key-controls, .st-key-chart, .st-key-top, .st-key-trend { padding: 1.2rem 1.4rem; }

/* Input */
[data-baseweb="select"] > div, [data-testid="stSelectbox"] [role="group"] {
    background: rgba(255, 255, 255, 0.8);
    border-radius: 14px;
    border-color: rgba(93, 118, 144, 0.2);
}

/* KPI: total sebagai elemen utama */
.kpis { display: grid; grid-template-columns: 1.7fr 1fr 1fr; gap: 1rem; margin: 0.4rem 0 1rem; }
.kpi { padding: 1.3rem 1.5rem; display: flex; flex-direction: column; justify-content: space-between; gap: 0.6rem; }
.kpi span { color: #65707d; font-weight: 500; }
.kpi b { font-size: 2.3rem; font-weight: 800; line-height: 1; }
.kpi.main { background: linear-gradient(125deg, #4f657e 0%, #64778b 52%, #77908a 100%); border-color: rgba(255,255,255,0.5); }
.kpi.main span, .kpi.main b { color: #fff; }
.kpi.main b { font-size: clamp(3rem, 7vw, 4.6rem); }

/* Tab berbentuk pil kaca */
.stTabs [role="tablist"] {
    gap: 4px; padding: 5px; width: fit-content; max-width: 100%;
    background: rgba(255, 255, 255, 0.55);
    border: 1px solid #fff; border-radius: 999px;
}
.stTabs [role="tab"] { height: 2.4rem; padding: 0 1.2rem; border-radius: 999px; }
.stTabs [role="tab"] p { color: #65707d; font-weight: 600; }
.stTabs [role="tab"][aria-selected="true"] { background: #2f3844; }
.stTabs [role="tab"][aria-selected="true"] p { color: #fff; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"],
.stTabs .react-aria-SelectionIndicator { display: none; }
.stTabs [role="tablist"]::after, .stTabs [role="tablist"]::before { display: none; }

[data-testid="stDataFrame"] { border-radius: 16px; overflow: hidden; }
.stDownloadButton button {
    background: #2f3844; color: #fff; border: none; border-radius: 999px; padding: 0.6rem 1.4rem;
}
.stDownloadButton button p { color: #fff; }
.stDownloadButton button:hover { background: #5d7690; color: #fff; }
.stDownloadButton button:focus-visible { outline: 3px solid #5d7690; outline-offset: 2px; }

.stApp h3 { font-size: 1.3rem; }

@media (max-width: 640px) {
    .stTabs [role="tab"] { padding: 0 0.75rem; }
    .stTabs [role="tab"] p { font-size: 0.85rem; }
    .kpis { grid-template-columns: 1fr 1fr; }
    .kpi.main { grid-column: 1 / -1; }
    .kpi b { font-size: 1.7rem; }
}
</style>
"""
st.markdown(GLASS_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Grafik Altair berlatar transparan
# ---------------------------------------------------------------------------
def style_chart(chart, height=300):
    return (
        chart.properties(height=height, background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            gridColor=GRID, domain=False, ticks=False, labelPadding=8,
            labelColor=MUTED, titleColor=MUTED, labelFontSize=12,
        )
        .configure_legend(labelColor=INK, labelFontSize=12, orient="top", title=None)
    )


def forecast_chart(actual, pred):
    """Garis aktual menyambung ke garis prediksi (putus-putus), tanpa penghalusan."""
    a = pd.DataFrame({"Tanggal": actual.index, "Unit": actual.values, "Seri": "Aktual"})
    p = pd.DataFrame({"Tanggal": pred.index, "Unit": pred.values, "Seri": "Prediksi"})
    link = a.tail(1).assign(Seri="Prediksi")  # titik sambung
    data = pd.concat([a, link, p], ignore_index=True)

    x = alt.X("Tanggal:T", title=None, axis=alt.Axis(format="%d/%m", grid=False))
    y = alt.Y("Unit:Q", title="Unit terjual")
    color = alt.Color("Seri:N", scale=alt.Scale(domain=["Aktual", "Prediksi"], range=[VIOLET, CORAL]))
    tip = [alt.Tooltip("Tanggal:T", format="%d-%m-%Y"), "Seri:N", alt.Tooltip("Unit:Q", format=".1f")]

    # Latar tipis penanda rentang prediksi (bukan interval kepercayaan)
    zone = alt.Chart(pd.DataFrame({"mulai": [actual.index[-1]], "akhir": [pred.index[-1]]})).mark_rect(
        color=CORAL, opacity=0.08,
    ).encode(x="mulai:T", x2="akhir:T")
    lines = alt.Chart(data).mark_line(strokeWidth=2.6, strokeJoin="round").encode(
        x=x, y=y, color=color, tooltip=tip,
        strokeDash=alt.StrokeDash("Seri:N", legend=None,
                                  scale=alt.Scale(domain=["Aktual", "Prediksi"], range=[[1, 0], [6, 4]])),
    )
    dots = alt.Chart(p).mark_circle(size=75, opacity=1).encode(x=x, y=y, color=color, tooltip=tip)
    return style_chart(zone + lines + dots, 330)


def area_chart(series):
    data = series.rename("Unit").reset_index().rename(columns={DATE_COL: "Tanggal"})
    gradient = alt.Gradient(
        gradient="linear",
        stops=[alt.GradientStop(color="rgba(93,118,144,0.0)", offset=0),
               alt.GradientStop(color="rgba(93,118,144,0.38)", offset=1)],
        x1=1, x2=1, y1=1, y2=0,
    )
    chart = alt.Chart(data).mark_area(
        line={"color": VIOLET, "strokeWidth": 2}, color=gradient,
    ).encode(
        x=alt.X("Tanggal:T", title=None, axis=alt.Axis(format="%d/%m", grid=False)),
        y=alt.Y("Unit:Q", title="Unit terjual"),
        tooltip=[alt.Tooltip("Tanggal:T", format="%d-%m-%Y"), alt.Tooltip("Unit:Q", format=".0f")],
    )
    return style_chart(chart, 280)


def top_bar_chart(top):
    data = top.rename("Unit").reset_index()
    chart = alt.Chart(data).mark_bar(cornerRadiusEnd=8, color=VIOLET).encode(
        y=alt.Y(f"{PROD_COL}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X("Unit:Q", title="Total unit terjual"),
        tooltip=[alt.Tooltip(f"{PROD_COL}:N", title="Produk"), alt.Tooltip("Unit:Q", format=",.0f")],
    )
    return style_chart(chart, max(220, 34 * len(data)))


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
    <div class="title">
        <h1>Prediksi permintaan coffee shop</h1>
        <p>Rencanakan stok dari pola penjualan historis. Capstone Project Data Science &amp; Generative AI.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
if art["demo"]:
    st.warning("MODE DEMO: memakai data dan model dummy. Letakkan folder `artifacts/` hasil notebook "
               "Capstone di samping `app.py` untuk memakai model asli.")

with st.container(key="controls"):
    k1, k2, k3 = st.columns([1, 1, 1.2], gap="medium")
    store = k1.selectbox("Cabang", sorted(history[STORE_COL].unique()))
    product = k2.selectbox("Produk", sorted(history[PROD_COL].unique()))
    horizon = k3.slider("Prediksi berapa hari ke depan?", min_value=1, max_value=14, value=7)

tab_pred, tab_hist, tab_model = st.tabs(["Prediksi", "Data historis", "Tentang model"])

with tab_pred:
    try:
        hist_series, fc = forecast(art, store, product, horizon)
    except ValueError as e:
        st.error(str(e))
    else:
        peak = fc.loc[fc["Prediksi"].idxmax()]
        st.markdown(
            f"""
            <div class="kpis">
                <div class="kpi main"><span>Perkiraan terjual {horizon} hari ke depan</span>
                    <b>{fc['Prediksi'].sum():,.0f} unit</b>
                    <span>{html.escape(str(product))} di {html.escape(str(store))}</span></div>
                <div class="kpi"><span>Rata-rata per hari</span><b>{fc['Prediksi'].mean():,.1f}</b><span>unit</span></div>
                <div class="kpi"><span>Hari puncak</span><b>{peak['Tanggal']:%d/%m}</b>
                    <span>{peak['Prediksi']:,.1f} unit</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tail = hist_series.tail(30).set_index(DATE_COL)[TARGET_COL]
        pred = fc.set_index("Tanggal")["Prediksi"]
        with st.container(key="chart"):
            st.subheader("Penjualan 30 hari terakhir dan prediksinya")
            st.altair_chart(forecast_chart(tail, pred), width="stretch", theme=None)
            st.caption(f"Data historis sampai {last_date:%d-%m-%Y}.")

        table = fc.copy()
        table["Tanggal"] = table["Tanggal"].dt.strftime("%d-%m-%Y")
        table["Prediksi"] = table["Prediksi"].round(1)
        st.dataframe(table, width="stretch", hide_index=True)
        st.download_button("Unduh hasil prediksi (CSV)", table.to_csv(index=False).encode("utf-8"),
                           file_name=f"prediksi_{product}_{store}.csv".replace(" ", "_"), mime="text/csv")

with tab_hist:
    with st.container(key="top"):
        st.subheader(f"Produk terlaris di {store}")
        top = (history[history[STORE_COL] == store].groupby(PROD_COL)[TARGET_COL].sum()
               .sort_values(ascending=False).head(10))
        st.altair_chart(top_bar_chart(top), width="stretch", theme=None)

    with st.container(key="trend"):
        st.subheader(f"Tren harian {product} (90 hari terakhir)")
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