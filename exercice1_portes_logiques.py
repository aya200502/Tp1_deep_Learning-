# ============================================================
# TP N°1 – SLP | Exercice 1 : Portes logiques AND et OR
# TDIA2-S4 / 2025-26
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron as SKPerceptron
from sklearn.metrics import accuracy_score
import tensorflow as tf
from tensorflow import keras

# ============================================================
# Données pour AND et OR
# ============================================================
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

y_and = np.array([0, 0, 0, 1])
y_or  = np.array([0, 1, 1, 1])

# ============================================================
# 1. Implémentation FROM SCRATCH
# ============================================================
class PerceptronScratch:
    def __init__(self, learning_rate=0.1, n_epochs=100):
        self.lr = learning_rate
        self.n_epochs = n_epochs
        self.weights = None
        self.bias = None

    def step(self, z):
        return 1 if z >= 0 else 0

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for epoch in range(self.n_epochs):
            for i in range(n_samples):
                z = np.dot(X[i], self.weights) + self.bias
                y_hat = self.step(z)
                error = y[i] - y_hat
                self.weights += self.lr * error * X[i]
                self.bias    += self.lr * error

    def predict(self, X):
        return np.array([self.step(np.dot(x, self.weights) + self.bias) for x in X])

print("=" * 50)
print("FROM SCRATCH")
print("=" * 50)

for gate_name, y_gate in [("AND", y_and), ("OR", y_or)]:
    p = PerceptronScratch(learning_rate=0.1, n_epochs=100)
    p.fit(X, y_gate)
    preds = p.predict(X)
    acc = accuracy_score(y_gate, preds)
    print(f"\nPorte {gate_name}:")
    print(f"  Prédictions : {preds}")
    print(f"  Attendu     : {y_gate}")
    print(f"  Précision   : {acc * 100:.1f}%")
    print(f"  Poids : {p.weights}, Biais : {p.bias}")

# ============================================================
# 2. Implémentation avec SCIKIT-LEARN
# ============================================================
print("\n" + "=" * 50)
print("SCIKIT-LEARN")
print("=" * 50)

for gate_name, y_gate in [("AND", y_and), ("OR", y_or)]:
    clf = SKPerceptron(max_iter=1000, tol=1e-3, random_state=42)
    clf.fit(X, y_gate)
    preds = clf.predict(X)
    acc = accuracy_score(y_gate, preds)
    print(f"\nPorte {gate_name}:")
    print(f"  Prédictions : {preds}")
    print(f"  Attendu     : {y_gate}")
    print(f"  Précision   : {acc * 100:.1f}%")

# ============================================================
# 3. Implémentation avec KERAS
# ============================================================
print("\n" + "=" * 50)
print("KERAS")
print("=" * 50)

for gate_name, y_gate in [("AND", y_and), ("OR", y_or)]:
    model = keras.Sequential([
        keras.layers.Dense(1, activation='sigmoid', input_shape=(2,))
    ])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.1),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    model.fit(X, y_gate, epochs=500, verbose=0)
    preds = (model.predict(X, verbose=0) >= 0.5).astype(int).flatten()
    acc = accuracy_score(y_gate, preds)
    print(f"\nPorte {gate_name}:")
    print(f"  Prédictions : {preds}")
    print(f"  Attendu     : {y_gate}")
    print(f"  Précision   : {acc * 100:.1f}%")

# ============================================================
# Visualisation des frontières de décision (from scratch)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for ax, (gate_name, y_gate) in zip(axes, [("AND", y_and), ("OR", y_or)]):
    p = PerceptronScratch()
    p.fit(X, y_gate)

    xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200),
                         np.linspace(-0.5, 1.5, 200))
    Z = p.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlGn')
    ax.scatter(X[:, 0], X[:, 1], c=y_gate, cmap='RdYlGn',
               edgecolors='k', s=100, zorder=5)
    ax.set_title(f"Porte {gate_name} – Frontière de décision")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/ex1_portes_logiques.png", dpi=120)
plt.show()
print("\n[Commentaire]")
print("Le Perceptron peut apprendre AND et OR car ces fonctions sont linéairement séparables.")
print("Il ne pourrait PAS apprendre XOR (non linéairement séparable).")
