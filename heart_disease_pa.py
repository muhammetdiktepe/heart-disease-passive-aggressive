import warnings
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

model_parametreleri = {
    "C": 0.01,
    "max_iter": 1000,
    "tol": 1e-3,
    "loss": "hinge",
    "class_weight": "balanced",
    "random_state": 42,
}

veri = pd.read_csv("data/heart_disease.csv")
print("Veri boyutu:", veri.shape)

veri = veri.dropna(subset=["Heart Disease Status"])

y = (veri["Heart Disease Status"] == "Yes").astype(int)
X = veri.drop(columns=["Heart Disease Status"])

sayisal_sutunlar = X.select_dtypes(include="number").columns
kategorik_sutunlar = X.select_dtypes(exclude="number").columns

X[sayisal_sutunlar] = X[sayisal_sutunlar].fillna(X[sayisal_sutunlar].median())
X[kategorik_sutunlar] = X[kategorik_sutunlar].fillna(X[kategorik_sutunlar].mode().iloc[0])

X = pd.get_dummies(X, columns=kategorik_sutunlar, drop_first=True, dtype=int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

olcekleyici = StandardScaler()
X_train = olcekleyici.fit_transform(X_train)
X_test = olcekleyici.transform(X_test)

model = PassiveAggressiveClassifier(**model_parametreleri)
model.fit(X_train, y_train)

y_tahmin = model.predict(X_test)

metrikler = {
    "Accuracy": accuracy_score(y_test, y_tahmin),
    "Precision": precision_score(y_test, y_tahmin, zero_division=0),
    "Recall": recall_score(y_test, y_tahmin, zero_division=0),
    "F1_Score": f1_score(y_test, y_tahmin, zero_division=0),
}

print("\nModel parametreleri:")
for ad, deger in model_parametreleri.items():
    print(f"  {ad}: {deger}")

print("\nMetrikler (test verisi):")
for ad, deger in metrikler.items():
    print(f"  {ad}: {deger:.4f}")

import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri(uri="http://127.0.0.1:5000/")
mlflow.set_experiment("Muhammet Diktepe 2505911002")

with mlflow.start_run(run_name="Passive Aggressive"):
    mlflow.set_tag("mlflow.user", "Muhammet Diktepe 2505911002")
    mlflow.log_params(model_parametreleri)
    mlflow.log_metrics(metrikler)
    mlflow.sklearn.log_model(model, name="model")
