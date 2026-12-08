"""
Kalp Hastalığı Sınıflandırması - Passive Aggressive Classifier

Veri seti: https://www.kaggle.com/datasets/oktayrdeki/heart-disease
Hedef sütun: "Heart Disease Status" (Yes / No)

Passive Aggressive algoritmasının mantığı:
  - Model her örneğe bakıp bir tahmin yapar.
  - Tahmin DOĞRU ve yeterince eminse -> hiçbir şey değiştirmez (PASİF).
  - Tahmin YANLIŞ ise -> ağırlıkları, o hatayı düzeltecek kadar
    sert biçimde günceller (AGRESİF).
  - C parametresi bu "agresifliğin" üst sınırıdır.
"""

import warnings
import pandas as pd

# scikit-learn 1.8'de PassiveAggressiveClassifier "ileride kaldırılacak" uyarısı veriyor
# (1.10'da kaldırılacak). Kod 1.8 / 1.9'da sorunsuz çalışır; uyarıyı gizliyoruz.
warnings.filterwarnings("ignore", category=FutureWarning)

from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ------------------------------------------------------------------
# 1) MODEL PARAMETRELERİ (bir değişkende tutuluyor)
# ------------------------------------------------------------------
model_parametreleri = {
    "C": 0.01,                  # Agresiflik sınırı: küçük = daha yumuşak güncelleme
    "max_iter": 1000,           # Veri üzerinden en fazla kaç tur geçilecek
    "tol": 1e-3,                # İyileşme bu değerin altına düşerse dur
    "loss": "hinge",            # Hata ölçüsü (PA-I yöntemi)
    "class_weight": "balanced", # Veri dengesiz (%80 No, %20 Yes) -> azınlık sınıfa daha çok ağırlık
    "random_state": 42,         # Sonuçlar her çalıştırmada aynı çıksın
}

# ------------------------------------------------------------------
# 2) VERİYİ YÜKLE
# ------------------------------------------------------------------
veri = pd.read_csv("data/heart_disease.csv")
print("Veri boyutu:", veri.shape)

# Hedef sütunu boş olan satırları at
veri = veri.dropna(subset=["Heart Disease Status"])

# Hedef: Yes -> 1, No -> 0
y = (veri["Heart Disease Status"] == "Yes").astype(int)
X = veri.drop(columns=["Heart Disease Status"])

# ------------------------------------------------------------------
# 3) EKSİK VERİLERİ DOLDUR
# ------------------------------------------------------------------
sayisal_sutunlar = X.select_dtypes(include="number").columns
kategorik_sutunlar = X.select_dtypes(exclude="number").columns

# Sayısal sütunlar -> medyan ile, kategorik sütunlar -> en sık değer ile
X[sayisal_sutunlar] = X[sayisal_sutunlar].fillna(X[sayisal_sutunlar].median())
X[kategorik_sutunlar] = X[kategorik_sutunlar].fillna(X[kategorik_sutunlar].mode().iloc[0])

# ------------------------------------------------------------------
# 4) KATEGORİK SÜTUNLARI SAYIYA ÇEVİR (One-Hot Encoding)
#    Örn: Gender -> Gender_Male (0/1)
# ------------------------------------------------------------------
X = pd.get_dummies(X, columns=kategorik_sutunlar, drop_first=True, dtype=int)

# ------------------------------------------------------------------
# 5) EĞİTİM / TEST AYIRIMI (%80 eğitim, %20 test)
#    stratify=y -> iki kümede de Yes/No oranı aynı kalsın
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------------------------------------------
# 6) ÖLÇEKLENDİRME
#    Passive Aggressive ağırlık tabanlı bir model; Yaş (~50) ile
#    Kolesterol (~250) gibi farklı ölçekteki sütunları eşitlemek gerekir.
#    Scaler sadece eğitim verisiyle "fit" edilir (test verisi sızmasın).
# ------------------------------------------------------------------
olcekleyici = StandardScaler()
X_train = olcekleyici.fit_transform(X_train)
X_test = olcekleyici.transform(X_test)

# ------------------------------------------------------------------
# 7) MODELİ EĞİT
# ------------------------------------------------------------------
model = PassiveAggressiveClassifier(**model_parametreleri)
model.fit(X_train, y_train)

# ------------------------------------------------------------------
# 8) TAHMİN VE METRİKLER (bir değişkende tutuluyor)
# ------------------------------------------------------------------
y_tahmin = model.predict(X_test)

metrikler = {
    "Accuracy": accuracy_score(y_test, y_tahmin),
    "Precision": precision_score(y_test, y_tahmin, zero_division=0),
    "Recall": recall_score(y_test, y_tahmin, zero_division=0),
    "F1 Score": f1_score(y_test, y_tahmin, zero_division=0),
}

# ------------------------------------------------------------------
# 9) SONUÇLARI YAZDIR
# ------------------------------------------------------------------
print("\nModel parametreleri:")
for ad, deger in model_parametreleri.items():
    print(f"  {ad}: {deger}")

print("\nMetrikler (test verisi):")
for ad, deger in metrikler.items():
    print(f"  {ad}: {deger:.4f}")
