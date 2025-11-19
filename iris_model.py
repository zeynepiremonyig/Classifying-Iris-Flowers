from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. DATA PREPARATION
df = pd.read_csv("Iris.csv")
print(df.head()) # Preview the data

# Removing the 'Id' column because it doesn't work
df = df.drop(columns=["Id"])

# Features (x) and target label (y)
X = df.drop("Species", axis=1) #features
y = df["Species"] #species

# Separate it as 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. DATA MINING (Visualization)
# Scatter plot: Petal Length vs Width
sns.scatterplot(data=df, x="PetalLengthCm", y="PetalWidthCm", hue="Species")
plt.title("Petal Length vs Width (According to types)")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.show()

# Histograms of all features
df.hist(figsize=(10,8))
plt.suptitle("Histogram of all features")
plt.show()

# 3. MODEL SELECTION
models = {
    "KNN": KNeighborsClassifier(n_neighbors=3),
    "SVM": SVC(kernel="linear"),
    "Random Forest": RandomForestClassifier(n_estimators=100)
}

# 4. TRAIN THE MODEL
for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name} model trained successfully.")

# 5. MODEL EVALUATION
for name, model in models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n📌 {name} model correctness rate: {acc:.2f}")
    print(f"{name} Classification Report:\n{classification_report(y_test, y_pred)}")

#6. INTERPRET THE RESULTS
# The reports above help us understand how well the model performed for each class
# We can observe the precision, recall, and f1-score for each species

# 7. CROSS-VALIDATION
print("\n🔄 Cross-Validation Score:")

for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5) #Splits data in 5 different ways
    print(f"{name} - Average Accuracy: {np.mean(scores):.2f}") #Calculates the average accuracy of these 5 tests

#8. MODEL OPTIMIZATION (Grid Search)
print("\n🔍 Grid Search Results:")
#KNN
knn_param_grid = {'n_neighbors': [1, 3, 5, 7, 9]}
knn_grid = GridSearchCV(KNeighborsClassifier(), knn_param_grid, cv=5)
knn_grid.fit(X, y)
print(f"KNN - Best params: {knn_grid.best_params_}, Best score: {round(knn_grid.best_score_, 2)}")

#SVM
svm_param_grid = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
svm_grid = GridSearchCV(SVC(), svm_param_grid, cv=5)
svm_grid.fit(X, y)
print(f"SVM - Best params: {svm_grid.best_params_}, Best score: {round(svm_grid.best_score_, 2)}")

#Random Forest
rf_param_grid = {'n_estimators': [50, 100, 150], 'max_depth': [None, 5, 10]}
rf_grid = GridSearchCV(RandomForestClassifier(), rf_param_grid, cv=5)
rf_grid.fit(X, y)
print(f"Random Forest - Best params: {rf_grid.best_params_}, Best score: {round(rf_grid.best_score_, 2)}")

