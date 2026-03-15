import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder


data = pd.read_csv("heart_attack_dataset.csv")
df = pd.DataFrame(data)
print(data.head())
print(data.tail())

print("Dataset Preview:")
print(data.head())

# Features and Target
X = data[['Age','HeartRate','BloodPressure','BloodSugar','Troponin']]
y = data['HeartAttack']


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# KNN Model
knn = KNeighborsClassifier(n_neighbors=3)

# Train model
knn.fit(X_train, y_train)

# Prediction
y_pred = knn.predict(X_test)
print("Predicted:", y_pred)

df.isnull().sum()
df = df.dropna(subset=["HeartAttack"])
df.isnull().sum()
# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Visualization
plt.hist(df["HeartAttack"], bins=10)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

plt.figure(figsize=(10, 6))
sns.boxplot(y=df['HeartAttack'])
plt.title("Boxplot of HeartAttack")
plt.ylabel("HeartAttack")
plt.show()

df.select_dtypes(include='number').corr()
sns.heatmap(df.select_dtypes(include='number').corr(),annot=True,cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

plt.scatter(df['HeartRate'], df['BloodPressure'])
plt.xlabel("HeartRate")
plt.ylabel("BloodPressure")
plt.show()

sns.pairplot(df[['Age','HeartRate','BloodPressure','BloodSugar','Troponin']])
plt.show()

# Predict new patient
new_patient = [[55,105,150,160,0.9]]
new_patient = scaler.transform(new_patient)

prediction = knn.predict(new_patient)

if prediction[0] == 1:
    print("\nPrediction: High Risk of Heart Attack")
else:
    print("\nPrediction: Low Risk of Heart Attack")
