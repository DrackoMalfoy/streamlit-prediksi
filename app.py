"""Aplikasi Streamlit: Prediksi Permintaan Produk Coffee Shop (Capstone DSGA).

Alur:
  notebook Capstone (tahap Assess) -> folder artifacts/ (model terbaik, fitur, riwayat penjualan harian)
  -> aplikasi ini memuat model dan memprediksi penjualan N hari ke depan per cabang dan produk.

Jika folder artifacts/ belum ada, aplikasi berjalan dalam MODE DEMO
memakai data dan model dummy supaya tampilan bisa langsung dicoba.
"""
import json
from pathlib import Path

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

st.set_page_config(page_title="Prediksi Permintaan Coffee Shop", page_icon="☕", layout="wide")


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

st.title("☕ Prediksi Permintaan Produk Coffee Shop")
st.caption("Capstone Project Data Science & Generative AI - membantu pemilik usaha merencanakan stok "
           "berdasarkan pola penjualan historis.")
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

    tail = hist_series.tail(30).set_index(DATE_COL)[TARGET_COL].rename("Aktual")
    pred = fc.set_index("Tanggal")["Prediksi"]
    chart = pd.concat([tail, pred], axis=1).sort_index()
    chart.loc[tail.index[-1], "Prediksi"] = tail.iloc[-1]  # sambungkan garis aktual ke prediksi
    st.subheader(f"{product} - {store}")
    st.line_chart(chart)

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
    st.bar_chart(top)

    st.subheader(f"Tren harian {product} - {store} (90 hari terakhir)")
    daily = (history[(history[STORE_COL] == store) & (history[PROD_COL] == product)]
             .sort_values(DATE_COL).tail(90).set_index(DATE_COL)[TARGET_COL])
    st.line_chart(daily)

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