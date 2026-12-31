# 📈 Stock Price Prediction with LSTM Neural Network (AAPL)

[![Streamlit App](https://img.shields.io/badge/Streamlit-Canl%C4%B1_Uygulama-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://anil-stock-price-prediction-with-lstm-project.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/Hugging_Face-Model_Deposu-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/Anl08By/Stock_Price_Prediction_with_LSTM_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Kaynak_Kod-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ANIL08BY/Stock_Price_Prediction_with_LSTM_Project)

Bu proje, Apple Inc. (**AAPL**) geçmiş hisse senedi fiyat serilerini (`Open`, `High`, `Low`, `Close`, `Volume`) kullanarak gelecekteki kapanış fiyatını (`USD`) tahmin eden **Uzun-Kısa Vadeli Bellek (`LSTM` - Long Short-Term Memory)**, **Yapay Sinir Ağları (`ANN`)** ve **10 farklı Geleneksel Makine Öğrenmesi Regresyon** modelini kapsar. Eğitilen tüm modeller **Hugging Face Hub** üzerinde depolanmış ve **Streamlit** üzerinde etkileşimli bir finansal tahmin paneline dönüştürülmüştür.

---

## 🔗 Proje Bağlantıları

- 🚀 **Canlı Uygulama (Streamlit):** [https://anil-stock-price-prediction-with-lstm-project.streamlit.app/](https://anil-stock-price-prediction-with-lstm-project.streamlit.app/)
- 🤗 **Model Ağırlıkları (Hugging Face):** [https://huggingface.co/Anl08By/Stock_Price_Prediction_with_LSTM_Project/tree/main](https://huggingface.co/Anl08By/Stock_Price_Prediction_with_LSTM_Project/tree/main)
- 💻 **GitHub Reposu:** [https://github.com/ANIL08BY/Stock_Price_Prediction_with_LSTM_Project](https://github.com/ANIL08BY/Stock_Price_Prediction_with_LSTM_Project)
- 📊 **Veri Seti (Kaggle):** [AAPL Stock Price Dataset](https://www.kaggle.com/datasets/himanshuagrawal26/aapl-stock-price)

---

## 🛠️ Metodoloji ve Finansal Zaman Serisi Yaklaşımı

1. **Veri Temizliği ve Kronolojik Düzen:**
   - Karışık tarih formatları standart `datetime` yapısına çevrilerek eskiden yeniye kronolojik sıralama yapılmış ve gelecekten geçmişe veri sızıntısını (`data leakage`) engellemek için tüm eğitim/test bölmeleri `shuffle=False` (%80 Eğitim, %20 Test) olarak kurgulanmıştır.
2. **Özellik Mühendisliği (Teknik Borsa Göstergeleri):**
   - **`daily_return`**: Günlük yüzdesel kapanış getirisi
   - **`hl_spread`**: Gün içi fiyat oynaklık makası (`High - Low`)
   - **`oc_diff`**: Günlük mum yönü ve gücü (`Close - Open`)
   - **`ma_7` & `ma_21`**: 7 ve 21 işlem günlük kısa/orta vadeli hareketli ortalamalar
3. **Alan Bilgisine Göre Aykırı Değer (Outlier) Stratejisi:**
   - Zaman serisinde satır silmek (`drop`), ardışık günler arasındaki $t-1, t, t+1$ zincirini ve 60 günlük `LSTM` penceresini bozacağı için hiçbir işlem günü silinmemiştir. Yardımcı volatilite ve işlem hacmi sütunlarındaki şoklar `%1 - %99` çeyreklik sınırlarına **baskılanarak (`clip`)** dengelenmiştir.
4. **Modelleme Mimarisi:**
   - **60 Günlük Kayan Pencere (`LSTM` & `ANN`):** Yalnızca eğitim dönemine `fit` edilen `MinMaxScaler` ile geçmiş **60 işlem gününün** kapanış dizisinden 61. günün fiyatı tahmin edilmiştir. İki katmanlı `LSTM(64 -> 32)` + `Dropout(0.2)` mimarisi `EarlyStopping` ile eğitilmiştir.
   - **Geleneksel Regresyon (`algo_test`):** Günlük OHLCV ve türetilen teknik göstergeler üzerinde `Linear`, `Ridge`, `Lasso`, `ElasticNet`, `GradientBoosting`, `RandomForest`, `XGBRegressor`, `KNeighbors`, `DecisionTree` ve `ExtraTree` modelleri karşılaştırılmıştır.

---

## 📈 Model Performansı ve Bulgular

- **LSTM & ANN (60 Günlük Sekans):** Gerçek dolar (`USD`) ölçeğine geri dönüştürülen (`inverse_transform`) test dönemi tahminlerinde **LSTM** modeli yüksek **$R^2$ (~%93 - %98 bandı)** ile düşük **`RMSE`** ve **`MAE`** değerleri üreterek trend dönüşlerini başarıyla izlemiştir.
- **Geleneksel Regresyon:** Yüksek otokorelasyonlu ve yukarı trendli fiyat serisinde doğrusal modeller (`LinearRegression`, `Ridge`) **$0.95+$ $R^2$** ile güçlü ekstrapolasyon sağlarken, ağaç tabanlı modeller eğitim tavan fiyatıyla sınırlı kaldığı için zaman serisi ekstrapolasyon farkı açıkça gözlemlenmiştir.
- **Residual (Artık Hata) Analizi:** Hata dağılımının `0 USD` merkezli simetrik normal dağılıma yakınsadığı ve modelde sistematik fiyatlama sapması (`bias`) bulunmadığı doğrulanmıştır.

---

## 🖥️ Streamlit Uygulama Özellikleri

Canlı uygulama iki ana sekmeden oluşur:

1. **🧠 60 Günlük Zaman Penceresi (`LSTM` & `ANN`):** Parametrik örnek trend üretimi, virgülle ayrılmış manuel 60 fiyat girişi veya CSV dosyası yükleme seçenekleriyle **61. işlem günü kapanış fiyatını** hem `LSTM` hem de `ANN` ile aynı anda tahmin eder.
2. **📊 Günlük Teknik Göstergeler (`10 Geleneksel ML Modeli`):** Günlük `Open`, `High`, `Low`, `Close`, `Volume`, `MA-7` ve `MA-21` değerlerinden türetilen göstergeleri otomatik hesaplayarak seçilen regresyon algoritmasıyla ertesi gün kapanış tahminini sunar.

---

## 📂 Proje Dizin Yapısı

```text
Stock_Price_Prediction_with_LSTM_Project/
├── Stock_Price_Prediction_with_LSTM_Project_Solution.ipynb       # Eğitim, EDA, Outlier ve LSTM/ML analiz Notebook'u
├── app.py                                                        # Hugging Face entegreli Streamlit tahmin uygulaması
├── requirements.txt                                              # Gerekli Python paketleri
├── .gitignore                                                    # Git hariç tutma kuralları
└── README.md                                                     # Proje dokümantasyonu
```

> **Not:** Eğitilen `aapl_lstm_model.keras`, `aapl_ann_model.keras`, ölçekleyiciler ve 10 geleneksel regresyon modeli (`saved_models_stock/`) doğrudan [Hugging Face Model Deposu](https://huggingface.co/Anl08By/Stock_Price_Prediction_with_LSTM_Project/tree/main) üzerinden yüklenmektedir.

---

## ⚙️ Yerel Kurulum ve Çalıştırma

```bash
# 1. Repoyu klonlayın
git clone https://github.com/ANIL08BY/Stock_Price_Prediction_with_LSTM_Project.git
cd Stock_Price_Prediction_with_LSTM_Project

# 2. Bağımlılıkları yükleyin
pip install -r requirements.txt

# 3. Streamlit uygulamasını başlatın
streamlit run app.py
```
