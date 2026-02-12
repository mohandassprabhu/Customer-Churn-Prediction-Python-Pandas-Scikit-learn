# ===============================
# 1. IMPORT LIBRARIES
# ===============================
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ===============================
# 2. LOAD DATASET
# ===============================

df = pd.read_csv("telecom_churn.csv")

# View basic info
print(df.head())
print(df.shape)
print(df.info())


# ===============================
# 3. DATA CLEANING
# ===============================

# Check missing values
print(df.isnull().sum())

# Convert TotalCharges to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Fill missing TotalCharges with median
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Drop unnecessary column
if 'customerID' in df.columns:
    df.drop('customerID', axis=1, inplace=True)


# ===============================
# 4. EXPLORATORY DATA ANALYSIS
# ===============================

# Churn count
sns.countplot(x='Churn', data=df)
plt.title("Churn Distribution")
plt.show()

# Tenure vs Churn
sns.boxplot(x='Churn', y='tenure', data=df)
plt.title("Tenure vs Churn")
plt.show()

# Monthly Charges vs Churn
sns.boxplot(x='Churn', y='MonthlyCharges', data=df)
plt.title("Monthly Charges vs Churn")
plt.show()


# ===============================
# 5. ENCODE CATEGORICAL COLUMNS
# ===============================

le = LabelEncoder()

for col in df.select_dtypes(include='object'):
    df[col] = le.fit_transform(df[col])


# ===============================
# 6. SPLIT FEATURES & TARGET
# ===============================

X = df.drop('Churn', axis=1)
y = df['Churn']


# ===============================
# 7. TRAIN-TEST SPLIT
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ===============================
# 8. TRAIN LOGISTIC REGRESSION MODEL
# ===============================

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


# ===============================
# 9. MAKE PREDICTIONS
# ===============================

y_pred = model.predict(X_test)


# ===============================
# 10. MODEL EVALUATION
# ===============================

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Classification Report
print("Classification Report:")
print(classification_report(y_test, y_pred))


# ===============================
# 11. FEATURE IMPORTANCE
# ===============================

importance = pd.Series(model.coef_[0], index=X.columns)
importance.sort_values().plot(kind='barh', figsize=(8,6))
plt.title("Feature Importance")
plt.show()


# ===============================
# 12. PREDICT FOR A NEW CUSTOMER
# ===============================

new_customer = X.iloc[0:1]
prediction = model.predict(new_customer)
probability = model.predict_proba(new_customer)

print("Churn Prediction (0 = No, 1 = Yes):", prediction)
print("Churn Probability:", probability)

