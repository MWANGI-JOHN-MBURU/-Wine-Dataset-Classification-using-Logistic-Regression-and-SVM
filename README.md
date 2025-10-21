

# 🍷 Wine Dataset Classification using Logistic Regression and SVM

This project demonstrates data analysis and machine learning classification using the Wine dataset from Scikit-learn.
Two models — Logistic Regression and Support Vector Machine (SVM) — are implemented and compared for accuracy and performance.

## 📘 Overview

The Wine dataset is a classic machine learning dataset containing 13 numerical features that describe chemical properties of wine derived from three different cultivars (classes).
The goal is to build models that can accurately classify the type of wine based on these properties.

## 🧠 Objectives

Explore and visualize the dataset

Preprocess data for machine learning

Build and evaluate Logistic Regression and SVM models

Compare model performance using accuracy and classification reports

## 🧩 Dataset Information

The dataset consists of 178 samples and 14 columns, where:

13 columns represent chemical features (e.g., alcohol, flavanoids, magnesium)

1 column (target) represents the wine class label (0, 1, or 2)

## 🧰 Libraries Used

Pandas – data manipulation

NumPy – numerical operations

Matplotlib & Seaborn – visualization

Scikit-learn – model building and evaluation

## 📊 Data Loading and Exploration

```
from sklearn.datasets import load_wine
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```
## Load dataset
```
df = load_wine(as_frame=True).frame
df.head()
```

## Dataset info
```
df.shape
df.info()
df.describe()
```

## 🔍 Pairplot Visualization
```
sns.pairplot(df, hue='target')
```

## 🔥 Correlation Heatmap
```
sns.heatmap(df.corr(), annot=True, cmap='Blues')
plt.title('Feature Correlation Heatmap')
plt.show()
```

## ⚙️ Data Preprocessing
```
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = df.drop('target', axis=1)
y = df['target']
```
## Split the data
```
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

## Standardize features
```
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
```

## 🧮 Logistic Regression Model
```
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
```
## Train model
```
model = LogisticRegression()
model.fit(x_train, y_train)
```
## Predictions
```
prediction = model.predict(x_test)
```
## Evaluation
```
accuracy = accuracy_score(y_test, prediction)
print("Accuracy:", accuracy)

print("\nClassification Report:\n", classification_report(y_test, prediction))
```
## Confusion Matrix
```
cm = confusion_matrix(y_test, prediction)
sns.heatmap(cm, annot=True, cmap='Blues')
plt.title('Logistic Regression - Confusion Matrix')
plt.show()

```
## 🟢 Accuracy Achieved: 100%
Both training and test sets show perfect classification performance.

## 🤖 Support Vector Machine (SVM) Model
```
from sklearn.svm import SVC
```
## Train SVM model
```
mod2 = SVC()
mod2.fit(x_train, y_train)
```
## Predictions
```
pred2 = mod2.predict(x_test)
```
## Evaluation
```
accuracy2 = accuracy_score(y_test, pred2)
print("SVM Accuracy:", accuracy2)

print("\nClassification Report:\n", classification_report(y_test, pred2))
```
## Confusion Matrix
```
cm2 = confusion_matrix(y_test, pred2)
sns.heatmap(cm2, annot=True, cmap='Blues')
plt.title('SVM - Confusion Matrix')
plt.show()
```

## 🟢 Accuracy Achieved: 100%
The SVM model performed equally well on the dataset.

## 📈 Model Comparison
Model	Accuracy	Precision	Recall	F1-Score
Logistic Regression	1.00	1.00	1.00	1.00
SVM (RBF Kernel)	1.00	1.00	1.00	1.00

Both models achieved perfect classification on the test dataset.

## 🚀 Future Enhancements

Apply cross-validation to validate model performance

Perform hyperparameter tuning for SVM (e.g., C, gamma, and kernel)

Visualize decision boundaries for feature subsets

Experiment with other classifiers (Random Forest, KNN, etc.)

## 👨‍💻 Author

John Mwangi
Data Science & Machine Learning Enthusiast
