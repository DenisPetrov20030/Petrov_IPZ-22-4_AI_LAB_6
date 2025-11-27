import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import warnings
from sklearn.exceptions import UndefinedMetricWarning

# 1. Завантаження даних
URL = "https://raw.githubusercontent.com/susanli2016/Machine-Learning-with-Python/master/data/renfe_small.csv"
try:
    df = pd.read_csv(URL)
except Exception as e:
    print(f"Помилка при завантаженні даних: {e}")
    exit()

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

# 2. Вибір ознак та попередня обробка
TARGET_COLUMN = 'train_class'
df.columns = df.columns.str.lower().str.replace('[^a-zA-Z0-9_]', '', regex=True)

features_to_use = ['origin', 'destination', 'fare', 'price'] 

data = df[[TARGET_COLUMN] + features_to_use].copy().dropna()

data['price_binned'] = pd.cut(data['price'], bins=5, labels=False, include_lowest=True)

X_features = ['origin', 'destination', 'fare', 'price_binned']
X = data[X_features]
y = data[TARGET_COLUMN]

# 3. Кодування категоріальних ознак та цільової змінної
le = LabelEncoder()
X_encoded = X.copy()

for col in X_features:
    X_encoded[col] = le.fit_transform(X_encoded[col])

le_y = LabelEncoder()
y_encoded = le_y.fit_transform(y)
class_names = le_y.classes_

# 4. Розділення даних
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)

# 5. Застосування Категоріального Наївного Байєса
model = CategoricalNB()
model.fit(X_train, y_train)

# 6. Прогнозування та оцінка
y_pred = model.predict(X_test)

# 7. Формування виводу, схожого на зразок

print("Перші рядки набору даних:")
print(df.head(3).to_string())
print("\n[3 rows x 9 columns]\n")

conf_matrix = confusion_matrix(y_test, y_pred)
print("=== Матриця неточностей (Confusion Matrix) ===")
print(conf_matrix)

report = classification_report(
    y_test, 
    y_pred, 
    target_names=class_names, 
    output_dict=False,
    zero_division=0 
)
print("\n=== Детальний звіт класифікації ===")
print(report)