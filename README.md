# Şehir İçi "Domino Etkisi" Kriz ve Arıza Öngörü Sistemi

**Urban Domino-Effect Crisis & Fault Prediction System** — Belediye altyapı arıza çağrılarını (İBB 153 / NYC 311 tarzı) uçtan uca analiz eden, SLA ihlaline (kronik krize) dönüşecek arızaları önceden tahmin eden, ilçe risk profillerini ve zincirleme arıza koridorlarını tespit eden ve arızalar arası **domino etkisi** kurallarını çıkaran akıllı şehir veri madenciliği platformudur.

> **Tamamen Yerel & Deterministik:** Harici API anahtarı gerektirmez (`seed=42`). Tek komutla sentetik veri üretimi, ön işleme, 10 algoritmanın eğitimi/benchmark süreci ve koyu temalı **Akıllı Şehir Komuta Merkezi** web arayüzü çalıştırılabilir.

---

## Proje Amacı ve Problem Tanımı

Büyükşehirlerde altyapı arızaları birbirinden bağımsız gerçekleşmez: şiddetli bir fırtınada tıkanan mazgallar su baskınını, su baskını toplu taşıma gecikmelerini ve trafik sinyali arızalarını tetikler. Bu proje üç temel soruyu **10 farklı veri madenciliği algoritması** ile çözer:

1. **Sınıflandırma (SLA İhlali / Kriz Öngörüsü — 7 Algoritma):** Yeni gelen bir arıza çağrısı SLA süresini aşıp kronik krize (`is_sla_breach = 1`) dönüşecek mi?
2. **Kümeleme (Şehir Profili & Arıza Koridoru Tespiti — 2 Algoritma):** Hangi ilçeler benzer altyapı yaşlanması/risk profiline sahip (`K-Means`) ve şehir boyunca hangi hatlarda zincirleme arıza koridorları oluşuyor (`Single Linkage`)?
3. **Birliktelik Analizi (Domino Etkisi Kuralları — 1 Algoritma):** Aynı ilçede 24 saat içinde hangi arıza ve hava koşulları hangi ikincil krizleri tetikliyor (`Apriori`)?

---

## 10 Algoritma Mimarisi ve Rol Tablosu

Ders müfredatındaki **7 temel algoritma** hiçbir ML kütüphanesi kullanılmadan **saf Python + NumPy ile sıfırdan** (`src/from_scratch/`), **3 ileri düzey algoritma** ise endüstri standardı kütüphanelerle (`src/models/`) geliştirilmiştir:

| # | Algoritma | Uygulama | Kategori | Projedeki Rolü ve Matematiksel Temel | Kaynak Dosya |
|:-:|:---|:---|:---|:---|:---|
| 1 | **ID3** | Sıfırdan (NumPy) | Sınıflandırma | Ayrıklaştırılmış kategorik veride Shannon Entropisi $H(T) = -\sum p_i \log_2(p_i)$ ve Bilgi Kazancı ile çoklu dallanma ve okunabilir **EĞER-İSE** kuralları | `src/from_scratch/id3.py` |
| 2 | **C4.5** | Sıfırdan (NumPy) | Sınıflandırma | Karma (sayısal + kategorik) veri; sayısal niteliklerde komşu ortalamaları $t_i = (v_i + v_{i+1})/2$ ile en yüksek Bilgi Kazancını veren eşikten $\le t / > t$ bölünmesi | `src/from_scratch/c45.py` |
| 3 | **Twoing** | Sıfırdan (NumPy) | Sınıflandırma | Her düğümde zorunlu ikili bölünme; $\Phi(B \mid d) = 2 \cdot \frac{\|B_{sol}\|}{\|T\|} \cdot \frac{\|B_{sağ}\|}{\|T\|} \cdot \sum_j \|P(C_j \mid B_{sol}) - P(C_j \mid B_{sağ})\|$ maksimizasyonu | `src/from_scratch/twoing.py` |
| 4 | **Gini / CART** | Sıfırdan (NumPy) | Sınıflandırma | Her düğümde zorunlu ikili bölünme; $Gini(T) = 1 - \sum p_i^2$ formülüyle ağırlıklı kirliliği en düşük (0'a en yakın) bölünmenin seçimi | `src/from_scratch/gini_cart.py` |
| 5 | **KNN** | Sıfırdan (NumPy) | Sınıflandırma | Min-Max normalize $[0, 1]$ uzayda Öklid mesafesi; hem standart çoğunluk hem **ağırlıklı oylama ($1/d^2$)** modu | `src/from_scratch/knn.py` |
| 6 | **Random Forest** | `scikit-learn` | Sınıflandırma | Bagging tabanlı topluluk modeli ve özellik önem sıralaması (Feature Importance) | `src/models/ensemble_models.py` |
| 7 | **XGBoost** | `xgboost` | Sınıflandırma | Gradyan artırmalı (Gradient Boosting) topluluk modeli ve özellik önem sıralaması | `src/models/ensemble_models.py` |
| 8 | **K-Means** | Sıfırdan (NumPy) | Kümeleme | 20 ilçeyi arıza yoğunluğu, altyapı yaşı, çözüm süresi ve ekip doluluğuna göre kümeleme; iterasyon bazlı $E^2$ kaydı | `src/from_scratch/kmeans.py` |
| 9 | **Single Linkage** | Sıfırdan (NumPy) | Kümeleme | Yüksek riskli GPS noktalarında elemanlar arası minimum Öklid uzaklığıyla zincirleme arıza koridorları ve dendrogram | `src/from_scratch/single_linkage.py` |
| 10 | **Apriori** | `mlxtend` | Birliktelik | 24 saatlik ilçe kriz sepetlerinden (`crisis_baskets.csv`) Support, Confidence ve Lift ile domino kuralları | `src/models/apriori_engine.py` |

---

## Proje Klasör Mimarisi

```text
urban-domino-crisis-predictor/
├── .streamlit/
│   └── config.toml                 # Koyu Akıllı Şehir teması ayarları
├── data/
│   ├── urban_faults.csv            # 2.500 satırlık sentetik belediye arıza verisi
│   └── crisis_baskets.csv          # 600 adet 24 saatlik ilçe kriz sepeti
├── results/
│   ├── benchmark_metrics.json      # Tüm 10 algoritmanın değerlendirme metrikleri
│   └── model_artifacts.pkl         # Streamlit için önceden eğitilmiş model çıktıları
├── src/
│   ├── data/
│   │   └── generate_data.py        # Deterministik (seed=42) veri ve koridor üreteci
│   ├── preprocessing/
│   │   └── pipeline.py             # Eksik veri, aykırı değer kırpma, Min-Max & ID3 binning
│   ├── from_scratch/
│   │   ├── id3.py                  # ID3 (Sıfırdan)
│   │   ├── c45.py                  # C4.5 (Sıfırdan)
│   │   ├── twoing.py               # Twoing (Sıfırdan)
│   │   ├── gini_cart.py            # Gini / CART (Sıfırdan)
│   │   ├── knn.py                  # KNN (Sıfırdan - 1/d² & Çoğunluk)
│   │   ├── kmeans.py               # K-Means (Sıfırdan - E² geçmişi & Elbow)
│   │   └── single_linkage.py       # En Yakın Komşu / Single Linkage (Sıfırdan)
│   ├── models/
│   │   ├── ensemble_models.py      # Random Forest & XGBoost
│   │   └── apriori_engine.py       # mlxtend Apriori Domino Motoru
│   └── evaluation/
│       └── benchmark.py            # Stratified %80/%20 benchmark ve çıktı kaydı
├── tests/
│   └── test_algorithms.py          # 9 birim testi (pytest)
├── app.py                          # 5 sekmeli Streamlit + Plotly Komuta Merkezi
├── run_pipeline.py                 # Tek komutla veri + eğitim + benchmark betiği
├── requirements.txt                # Python bağımlılıkları
├── .gitignore
└── README.md
```

---

## Gerçek Benchmark Sonuçları (`seed=42`)

Tüm sınıflandırma modelleri aynı **Stratified %80 Eğitim (2.000) / %20 Test (500)** ayrımında değerlendirilmiştir. Hedef sızıntısını (data leakage) önlemek için `resolution_hours` sütunu sınıflandırıcı girdilerinden hariç tutulmuş, tüm eksik veri doldurma / aykırı değer kırpma / Min-Max ölçekleme istatistikleri yalnızca eğitim kümesinden öğrenilmiştir.

### 1. Sınıflandırma Arenası (7 Algoritma)

| Algoritma | Aile | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Eğitim Süresi (sn) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **XGBoost** | Topluluk (Boosting) | **0.7860** | 0.8286 | **0.8312** | **0.8299** | 0.8559 | 0.3948 |
| **Random Forest** | Topluluk (Ensemble) | 0.7600 | **0.8415** | 0.7611 | 0.7993 | **0.8624** | 0.8057 |
| **Gini / CART (Sıfırdan)** | Sıfırdan Karar Ağacı | 0.7580 | 0.8063 | 0.8089 | 0.8076 | 0.8024 | 0.5125 |
| **Twoing (Sıfırdan)** | Sıfırdan Karar Ağacı | 0.7520 | 0.8125 | 0.7866 | 0.7994 | 0.8089 | 0.6224 |
| **KNN (Sıfırdan, 1/d²)** | Sıfırdan Uzaklık | 0.7300 | 0.7737 | 0.8057 | 0.7894 | 0.8104 | **0.0001** |
| **C4.5 (Sıfırdan)** | Sıfırdan Karar Ağacı | 0.7260 | 0.8020 | 0.7484 | 0.7743 | 0.7911 | 0.3172 |
| **ID3 (Sıfırdan)** | Sıfırdan Karar Ağacı | 0.7240 | 0.8385 | 0.6943 | 0.7596 | 0.7836 | 0.3872 |

> **Gözlem:** Sayısal nitelikleri doğrudan komşu ortalamalarıyla bölen **C4.5**, ayrıklaştırılmış **ID3**'e kıyasla Recall (+5.4 puan), F1 (+1.5 puan) ve ROC-AUC (+0.75 puan) artışı sağlamıştır. Zorunlu ikili bölünme yapan **Twoing** ve **Gini / CART**, yüksek kardinaliteli kategorik sütunlarda parçalanmayı önleyerek sıfırdan karar ağaçları arasında en yüksek F1 skorlarına (~0.80–0.81) ulaşmıştır. **XGBoost** ve **Random Forest** ise doğrusal olmayan etkileşimleri yakalayarak en yüksek genel performansı vermiştir.

### 2. Kümeleme ve Birliktelik Analizi Özeti

- **Ön İşleme Denetimi:** 368 eksik hücre (sayısalda medyan, kategorikte mod) eksiksiz dolduruldu; 100 aykırı sensör/kayıt değeri (`infrastructure_age`: 30, `team_load_pct`: 40, `resolution_hours`: 30) kırpıldı.
- **K-Means (Sıfırdan):** 20 İstanbul ilçesi 5 normalize risk metriğiyle `K=4` profile ayrıldı; **3 iterasyonda** yakınsayarak toplam kare-hata $E^2 = 2.0932 \rightarrow 1.9374$ seviyesine indi (0.0145 sn).
- **Single Linkage (Sıfırdan):** En yoğun 180 yüksek riskli SLA ihlali GPS noktası üzerinde 0.1058 saniyede hiyerarşik bağlantı matrisi ve 5 zincirleme arıza koridoru çıkarıldı.
- **Apriori (`mlxtend`):** 600 kriz sepeti üzerinden **100 sık öğe kümesi** ve **280 birliktelik kuralı** keşfedildi (0.0235 sn). Örnek yüksek-lift kurallar:
  - `{Doğalgaz Kaçağı, Eski Altyapı} -> {Bölgesel Tahliye}` (Confidence: %88.9, Lift: 13.33)
  - `{Fırtına, Mazgal Tıkanıklığı} -> {Su Baskını, Toplu Taşıma Gecikmesi}`
  - `{Don, Eski Altyapı} -> {Su Patlağı, Yol Çökmesi}`

---

## Kurulum ve Çalıştırma

### 1. Bağımlılıkları Kurun
```bash
pip install -r requirements.txt
```

### 2. Uçtan Uca Veri Üretimi ve 10 Algoritma Pipeline'ını Çalıştırın
```bash
python run_pipeline.py
```
Bu komut `data/urban_faults.csv`, `data/crisis_baskets.csv`, `results/benchmark_metrics.json` ve `results/model_artifacts.pkl` dosyalarını deterministik olarak oluşturur.

### 3. Birim Testlerini Doğrulayın
```bash
pytest -v
```

### 4. Akıllı Şehir Komuta Merkezi Arayüzünü Başlatın
```bash
streamlit run app.py
```

---

## Streamlit Web Arayüzü Sekmeleri

1. **Genel Bakış & Şehir Haritası:** KPI kartları, interaktif karanlık temalı İstanbul arıza haritası, arıza tipi ve hava durumu × öncelik risk ısı haritası.
2. **Sınıflandırma Arenası (7 Algoritma):** Benchmark kıyaslama tablosu, performans & süre grafikleri, seçilebilir Confusion Matrix, sıfırdan ağaçların **EĞER-İSE** karar kuralları, RF/XGBoost özellik önem grafiği ve **7 Algoritmalı Canlı Kriz Simülatörü**.
3. **Kümeleme & Arıza Koridorları:** K-Means iterasyon/$E^2$ yakınsama + Elbow grafiği, 20 ilçe risk profili tablosu, Single Linkage interaktif koridor sayısı (`K=3..10`) ile harita üzeri zincir çizimi ve hiyerarşik dendrogram.
4. **Domino Etkisi (Apriori):** Support / Confidence / Lift slider'ları, tetikleyici filtresi, kural tablosu, yönlü domino tetiklenme ağı ve Support-Confidence-Lift balon grafiği.
5. **Algoritma Laboratuvarı:** Tüm 10 algoritmanın LaTeX matematiksel formülleri, veri gereksinimleri ve sistem rolleri.
