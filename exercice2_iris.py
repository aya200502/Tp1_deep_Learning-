# ============================================================
# TP N°1 – SLP | Exercice 2 : Classification Iris Setosa
# TDIA2-S4 / 2025-26
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron as SKPerceptron
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from tensorflow import keras

# ============================================================
# Chargement et préparation des données
# ============================================================
iris = load_iris()
X = iris.data[:, 2:4]       # longueur et largeur des pétales
y = (iris.target == 0).astype(int)  # 1 = Setosa, 0 = autres

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ============================================================
# Visualisation rapide du dataset
# ============================================================
plt.figure(figsize=(6, 4))
plt.scatter(X[y == 1, 0], X[y == 1, 1], label='Iris Setosa', marker='o', edgecolors='k')
plt.scatter(X[y == 0, 0], X[y == 0, 1], label='Autres', marker='s', edgecolors='k')
plt.xlabel("Longueur pétale (cm)")
plt.ylabel("Largeur pétale (cm)")
plt.title("Iris – Setosa vs Autres")
plt.legend()
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/ex2_iris_data.png", dpi=120)
plt.show()

# ============================================================
# 1. Implémentation FROM SCRATCH
# ============================================================
class PerceptronScratch:
    def __init__(self, lr=0.01, n_epochs=200):
        self.lr = lr
        self.n_epochs = n_epochs

    def fit(self, X, y):
        self.w = np.zeros(X.shape[1])
        self.b = 0
        for _ in range(self.n_epochs):
            for xi, yi in zip(X, y):
                pred = self._step(np.dot(xi, self.w) + self.b)
                err  = yi - pred
                self.w += self.lr * err * xi
                self.b += self.lr * err

    def _step(self, z):
        return 1 if z >= 0 else 0

    def predict(self, X):
        return np.array([self._step(np.dot(x, self.w) + self.b) for x in X])

p_scratch = PerceptronScratch(lr=0.01, n_epochs=200)
p_scratch.fit(X_train_sc, y_train)
y_pred_scratch = p_scratch.predict(X_test_sc)

print("=" * 50)
print("FROM SCRATCH")
print("=" * 50)
print(f"Précision : {accuracy_score(y_test, y_pred_scratch) * 100:.2f}%")
print(classification_report(y_test, y_pred_scratch, target_names=["Autres", "Setosa"]))

# ============================================================
# 2. Implémentation SCIKIT-LEARN
# ============================================================
clf_sk = SKPerceptron(max_iter=1000, tol=1e-3, random_state=42)
clf_sk.fit(X_train_sc, y_train)
y_pred_sk = clf_sk.predict(X_test_sc)

print("=" * 50)
print("SCIKIT-LEARN")
print("=" * 50)
print(f"Précision : {accuracy_score(y_test, y_pred_sk) * 100:.2f}%")
print(classification_report(y_test, y_pred_sk, target_names=["Autres", "Setosa"]))

# ============================================================
# 3. Implémentation KERAS
# ============================================================
model = keras.Sequential([
    keras.layers.Dense(1, activation='sigmoid', input_shape=(2,))
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train_sc, y_train, epochs=300, verbose=0)

y_pred_keras = (model.predict(X_test_sc, verbose=0) >= 0.5).astype(int).flatten()

print("=" * 50)
print("KERAS")
print("=" * 50)
print(f"Précision : {accuracy_score(y_test, y_pred_keras) * 100:.2f}%")
print(classification_report(y_test, y_pred_keras, target_names=["Autres", "Setosa"]))

# ============================================================
# Visualisation frontières de décision
# ============================================================
def plot_decision(ax, model_type, predict_fn, X_train, y_train, title):
    xx, yy = np.meshgrid(np.linspace(X_train[:, 0].min() - 1, X_train[:, 0].max() + 1, 300),
                         np.linspace(X_train[:, 1].min() - 1, X_train[:, 1].max() + 1, 300))
    Z = predict_fn(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlGn')
    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='RdYlGn', edgecolors='k', s=50)
    ax.set_title(title)
    ax.set_xlabel("Longueur pétale (standardisée)")
    ax.set_ylabel("Largeur pétale (standardisée)")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

plot_decision(axes[0], "scratch", p_scratch.predict, X_train_sc, y_train, "From Scratch")
plot_decision(axes[1], "sklearn", clf_sk.predict, X_train_sc, y_train, "Scikit-learn")
plot_decision(axes[2], "keras",
              lambda X: (model.predict(X, verbose=0) >= 0.5).astype(int).flatten(),
              X_train_sc, y_train, "Keras")

plt.suptitle("Exercice 2 – Iris Setosa vs Autres")
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/ex2_iris_frontiere.png", dpi=120)
plt.show()
