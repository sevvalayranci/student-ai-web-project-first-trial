import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# 📊 Veri
data = {
    "math": [80, 90, 60, 95, 70, 50, 40, 85, 100, 30],
    "physics": [70, 85, 65, 90, 60, 55, 45, 80, 95, 40],
    "chemistry": [90, 88, 70, 92, 75, 60, 50, 85, 98, 35],
    "passed": [1, 1, 0, 1, 0, 0, 0, 1, 1, 0]
}

df = pd.DataFrame(data)

# 🎯 Giriş / Çıkış
X = df[["math", "physics", "chemistry"]]
y = df["passed"]

# ✂️ Train/Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42
)

# 🌲 Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# 💾 Kaydet
joblib.dump(model, "student_model.pkl")

print("Model başarıyla kaydedildi!")