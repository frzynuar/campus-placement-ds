# 1. Import Library
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 2. Load Data
df = pd.read_csv("data/Campus_Recruitment.csv")

print("Data Preview:")
print(df.head())

# 3. Data Cleaning
print("\nMissing Values:")
print(df.isnull().sum())

df.fillna(df.median(numeric_only=True), inplace=True)

# 4. Encoding Target
df['status kelulusan (Bekerja/Belum)'] = df['status kelulusan (Bekerja/Belum)'].map({
    'Placed': 1,
    'Not Placed': 0
})

# Encoding categorical features
df = pd.get_dummies(df, drop_first=True)

# 5. Split Feature & Target
X = df.drop(['status kelulusan (Bekerja/Belum)', 'ID', 'Gaji'], axis=1)
y = df['status kelulusan (Bekerja/Belum)']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. Model Training
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 7. Evaluation
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 8. Feature Importance
importances = pd.Series(model.feature_importances_, index=X.columns)
importances.sort_values().plot(kind='barh')
plt.title("Feature Importance")
plt.show()