import streamlit as st
import numpy as np
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download
import tensorflow as tf

st.set_page_config(
    page_title="AAPL Stock Price Prediction (LSTM)",
    page_icon="📈",
    layout="wide"
)

REPO_ID = "Anl08By/Stock_Price_Prediction_with_LSTM_Project"
MODEL_FOLDER = "saved_models_stock"
WINDOW_SIZE = 60

ML_REG_MODELS = [
    "Linear",
    "Ridge",
    "Lasso",
    "ElasticNet",
    "GradientBoosting",
    "RandomForest",
    "XGBRegressor",
    "KNeighbors",
    "DecisionTree",
    "ExtraTree"
]


def fetch_hf_file(filename: str) -> str:
    """Dosyayı önce saved_models_stock klasöründen, bulunamazsa kök dizinden indirir."""
    try:
        return hf_hub_download(repo_id=REPO_ID, filename=f"{MODEL_FOLDER}/{filename}")
    except Exception:
        return hf_hub_download(repo_id=REPO_ID, filename=filename)


@st.cache_resource
def load_seq_models():
    lstm_m = tf.keras.models.load_model(fetch_hf_file("aapl_lstm_model.keras"))
    ann_m = tf.keras.models.load_model(fetch_hf_file("aapl_ann_model.keras"))
    mm_sc = joblib.load(fetch_hf_file("minmax_scaler.pkl"))
    return lstm_m, ann_m, mm_sc


@st.cache_resource
def load_tab_model(model_name: str):
    std_sc = joblib.load(fetch_hf_file("standard_scaler.pkl"))
    reg_m = joblib.load(fetch_hf_file(f"{model_name}.pkl"))
    return std_sc, reg_m


st.title("📈 AAPL Hisse Senedi Kapanış Fiyatı Tahmini (LSTM & ANN & ML)")
st.markdown(
    "Apple Inc. (**AAPL**) hisse senedi için **60 günlük kayan zaman penceresi (`LSTM` / `ANN`)** "
    "veya **günlük teknik borsa göstergeleri (`10 Geleneksel Regresyon Modeli`)** ile sonraki gün kapanış fiyatını (`USD`) tahmin eder."
)

tab1, tab2 = st.tabs([
    "🧠 60 Günlük Zaman Penceresi (LSTM & ANN)",
    "📊 Günlük Teknik Göstergeler (Geleneksel ML)"
])

with tab1:
    st.subheader("Son 60 İşlem Günü Kapanış Fiyatı ile 61. Gün Tahmini")
    input_mode = st.radio(
        "Veri Giriş Yöntemi:",
        ["Parametrik Örnek 60 Günlük Seri Oluştur", "Manuel Fiyat Listesi (Virgülle Ayrılmış)", "CSV Dosyası Yükle (`close` sütunu içeren)"],
        horizontal=True
    )

    prices_60 = None

    if input_mode == "Parametrik Örnek 60 Günlük Seri Oluştur":
        c1, c2, c3 = st.columns(3)
        start_p = c1.number_input("60 Gün Önceki Fiyat (USD)", min_value=1.0, value=180.0, step=1.0)
        end_p = c2.number_input("Son Kapanış Fiyatı (USD)", min_value=1.0, value=195.0, step=1.0)
        noise_lvl = c3.slider("Günlük Dalgalanma (USD)", min_value=0.0, max_value=5.0, value=1.2, step=0.1)
        rng = np.random.default_rng(42)
        base_trend = np.linspace(start_p, end_p, WINDOW_SIZE)
        noise = rng.normal(0, noise_lvl, WINDOW_SIZE)
        noise[-1] = 0.0
        prices_60 = np.round(np.maximum(base_trend + noise, 1.0), 2)

    elif input_mode == "Manuel Fiyat Listesi (Virgülle Ayrılmış)":
        default_str = ", ".join([str(round(180 + i * 0.25, 2)) for i in range(WINDOW_SIZE)])
        raw_text = st.text_area("En az 60 adet kapanış fiyatını virgülle ayırarak girin:", value=default_str, height=110)
        parsed = [float(x.strip()) for x in raw_text.split(",") if x.strip()]
        if len(parsed) >= WINDOW_SIZE:
            prices_60 = np.array(parsed[-WINDOW_SIZE:], dtype=np.float32)
        else:
            st.warning(f"Şu an {len(parsed)} fiyat girdiniz. Tahmin için en az {WINDOW_SIZE} günlük fiyat gereklidir.")

    else:
        csv_file = st.file_uploader("İçinde `Close` veya `close` sütunu bulunan CSV yükleyin:", type=["csv"])
        if csv_file is not None:
            up_df = pd.read_csv(csv_file)
            up_df.columns = [c.strip().lower().replace("/last", "") for c in up_df.columns]
            if "close" in up_df.columns:
                clean_c = pd.to_numeric(
                    up_df["close"].astype(str).str.replace("$", "", regex=False).str.replace(",", "", regex=False),
                    errors="coerce"
                ).dropna().values
                if len(clean_c) >= WINDOW_SIZE:
                    prices_60 = clean_c[-WINDOW_SIZE:].astype(np.float32)
                else:
                    st.warning(f"CSV dosyasında en az {WINDOW_SIZE} satır kapanış fiyatı bulunmalıdır.")
            else:
                st.error("CSV dosyasında `close` sütunu bulunamadı.")

    if prices_60 is not None and len(prices_60) == WINDOW_SIZE:
        chart_df = pd.DataFrame({"Kapanış Fiyatı (USD)": prices_60}, index=range(1, WINDOW_SIZE + 1))
        st.line_chart(chart_df)

        if st.button("🚀 LSTM ve ANN ile 61. Gün Fiyatını Tahmin Et", type="primary", use_container_width=True):
            with st.spinner("LSTM ve ANN modelleri çalıştırılıyor..."):
                lstm_model, ann_model, mm_scaler = load_seq_models()
                scaled_seq = mm_scaler.transform(prices_60.reshape(-1, 1)).flatten()

                x_lstm = scaled_seq.reshape(1, WINDOW_SIZE, 1)
                x_ann = scaled_seq.reshape(1, WINDOW_SIZE)

                lstm_usd = float(mm_scaler.inverse_transform(lstm_model.predict(x_lstm, verbose=0))[0, 0])
                ann_usd = float(mm_scaler.inverse_transform(ann_model.predict(x_ann, verbose=0))[0, 0])
                last_close = float(prices_60[-1])

                m1, m2, m3 = st.columns(3)
                m1.metric("Son Kapanış (60. Gün)", f"${last_close:.2f}")
                m2.metric("LSTM 61. Gün Tahmini", f"${lstm_usd:.2f}", f"{lstm_usd - last_close:+.2f} USD")
                m3.metric("ANN 61. Gün Tahmini", f"${ann_usd:.2f}", f"{ann_usd - last_close:+.2f} USD")

with tab2:
    st.subheader("Günlük OHLCV ve Teknik Göstergeler ile Ertesi Gün Kapanış Tahmini")
    sel_ml = st.selectbox("Regresyon Algoritması Seçin:", ML_REG_MODELS)

    col_a, col_b, col_c = st.columns(3)
    open_p = col_a.number_input("Açılış Fiyatı (Open - USD)", min_value=0.1, value=192.50, step=0.5)
    high_p = col_b.number_input("Gün İçi En Yüksek (High - USD)", min_value=0.1, value=196.20, step=0.5)
    low_p = col_c.number_input("Gün İçi En Düşük (Low - USD)", min_value=0.1, value=191.80, step=0.5)

    col_d, col_e, col_f = st.columns(3)
    close_p = col_d.number_input("Günlük Kapanış (Close - USD)", min_value=0.1, value=195.10, step=0.5)
    prev_close_p = col_e.number_input("Önceki Gün Kapanış (Prev Close - USD)", min_value=0.1, value=193.00, step=0.5)
    volume_v = col_f.number_input("İşlem Hacmi (Volume)", min_value=1000.0, value=52000000.0, step=500000.0)

    col_g, col_h = st.columns(2)
    ma7_v = col_g.number_input("7 Günlük Hareketli Ortalama (MA-7 - USD)", min_value=0.1, value=193.40, step=0.5)
    ma21_v = col_h.number_input("21 Günlük Hareketli Ortalama (MA-21 - USD)", min_value=0.1, value=189.80, step=0.5)

    daily_ret = (close_p - prev_close_p) / prev_close_p if prev_close_p > 0 else 0.0
    hl_spread = high_p - low_p
    oc_diff = close_p - open_p

    st.caption(
        f"Otomatik Türetilen Özellikler -> **daily_return:** `{daily_ret:.4f}` | "
        f"**hl_spread:** `${hl_spread:.2f}` | **oc_diff:** `${oc_diff:+.2f}`"
    )

    if st.button("📈 Seçili ML Modeli ile Tahmin Et", use_container_width=True):
        with st.spinner("Model yükleniyor..."):
            std_scaler, reg_model = load_tab_model(sel_ml)
            feat_df = pd.DataFrame([{
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": volume_v,
                "daily_return": daily_ret,
                "hl_spread": hl_spread,
                "oc_diff": oc_diff,
                "ma_7": ma7_v,
                "ma_21": ma21_v
            }])
            pred_val = float(np.ravel(reg_model.predict(std_scaler.transform(feat_df)))[0])
            st.success(f"**{sel_ml}** Ertesi Gün Kapanış Tahmini: **${pred_val:.2f}** (`{pred_val - close_p:+.2f} USD`)")
