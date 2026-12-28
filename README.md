# Kalp Hastalığı Tahmini — Passive Aggressive Classifier

Bu projede [Heart Disease veri seti](https://www.kaggle.com/datasets/oktayrdeki/heart-disease) üzerinde
**Passive Aggressive Classifier** algoritması ile bir sınıflandırma modeli eğitilmiştir.

## Algoritma: Passive Aggressive

Doğrusal (lineer) bir sınıflandırıcıdır: her özelliğe bir ağırlık verir, ağırlıklı toplamın
işaretine göre "Yes" ya da "No" der. Adını öğrenme kuralından alır:

| Durum | Davranış |
|---|---|
| Tahmin doğru ve yeterince emin | **Pasif** — ağırlıklara dokunmaz |
| Tahmin yanlış (veya emin değil) | **Agresif** — ağırlıkları o hatayı düzeltecek kadar günceller |

`C` parametresi agresifliğin üst sınırıdır. Küçük `C` daha yumuşak, büyük `C` daha sert güncelleme demektir.

## Parametreler (`model_parametreleri` değişkeni)

| Parametre | Değer | Anlamı |
|---|---|---|
| `C` | 0.01 | Agresiflik sınırı |
| `max_iter` | 1000 | Veri üzerinden en fazla tur sayısı |
| `tol` | 0.001 | Durma eşiği |
| `loss` | hinge | Hata fonksiyonu (PA-I) |
| `class_weight` | balanced | Dengesiz veri için azınlık sınıfa daha fazla ağırlık |
| `random_state` | 42 | Tekrarlanabilirlik |

## Adımlar

1. Veriyi oku, hedefi `Yes → 1`, `No → 0` yap
2. Eksik değerleri doldur (sayısal: medyan, kategorik: en sık değer)
3. Kategorik sütunları One-Hot Encoding ile sayıya çevir
4. %80 eğitim / %20 test ayır (`stratify` ile sınıf oranı korunur)
5. `StandardScaler` ile ölçekle
6. Modeli eğit, test verisinde tahmin yap
7. Metrikleri `metrikler` değişkeninde tut

## Sonuçlar (`metrikler` değişkeni)

| Metrik | Değer |
|---|---|
| Accuracy | 0.5075 |
| Precision | 0.1994 |
| Recall | 0.4850 |
| F1_Score | 0.2826 |

**Yorum:** Veri dengesiz (%80 No, %20 Yes). `class_weight="balanced"` kullanılmasaydı model herkese
"No" diyerek ~%80 accuracy alırdı, ama Recall 0 olurdu, yani hiçbir hastayı yakalayamazdı.
Dengeleme ile model hastaların yaklaşık yarısını yakalıyor. Metriklerin düşük kalması, bu veri setindeki
özelliklerin hedefle ilişkisinin zayıf olmasından kaynaklanıyor.

## Çalıştırma

1. Veri setini Kaggle'dan indirip `heart_disease.csv` dosyasını `data/` klasörüne koyun.
2. MLflow sunucusunu başlatın (aşağıdaki MLflow bölümü).
3. Komutlar:

```bash
pip install -r requirements.txt
python heart_disease_pa.py
```

## MLflow

MLflow kısmı, dersteki `MlFlowileIlkDeneyim/ilkDeneyim.py` örneğinin düzenini izler
([semihacmali/Operasyonel-Yapay-Zeka](https://github.com/semihacmali/Operasyonel-Yapay-Zeka)).
Parametreler (`log_params`), metrikler (`log_metrics`) ve model (`log_model`) MLflow sunucusuna kaydedilir.

Kodu çalıştırmadan önce sunucuyu ayrı bir terminalde başlatın ve açık bırakın:

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Kod bittikten sonra sonuçlar http://127.0.0.1:5000 adresinde görünür.
