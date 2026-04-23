# ============================================================
# TP N°1 – SLP | Exercice 3 : Régression linéaire y = 2x + 1
# TDIA2-S4 / 2025-26
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron as SKPerceptron
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import tensorflow as tf
from tensorflow import keras

# ============================================================
# Génération des données y = 2x + 1 avec un peu de bruit
# ============================================================
np.random.seed(42)
x = np.linspace(-5, 5, 200)
y = 2 * x + 1 + np.random.normal(0, 0.5, len(x))

X = x.reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================================
# 1. Implémentation FROM SCRATCH (Perceptron régression = Adaline)
#    Pour la régression, on utilise une sortie linéaire (pas de seuil)
#    et on minimise l'erreur quadratique.
# ============================================================
class PerceptronRegression:
    """Perceptron adapté à la régression (sortie linéaire)."""
    def __init__(self, lr=0.01, n_epochs=1000):
        self.lr = lr
        self.n_epochs = n_epochs
        self.mse_history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0

        for _ in range(self.n_epochs):
            y_hat = X @ self.w + self.b
            errors = y - y_hat
            self.w += self.lr * X.T @ errors / n_samples
            self.b += self.lr * errors.mean()
            self.mse_history.append(mean_squared_error(y, y_hat))

    def predict(self, X):
        return X @ self.w + self.b

p_reg = PerceptronRegression(lr=0.01, n_epochs=1000)
p_reg.fit(X_train, y_train)
y_pred_scratch = p_reg.predict(X_test)
mse_scratch = mean_squared_error(y_test, y_pred_scratch)

print("=" * 50)
print("FROM SCRATCH")
print("=" * 50)
print(f"MSE  : {mse_scratch:.4f}")
print(f"Poids appris : w={p_reg.w[0]:.4f}, b={p_reg.b:.4f}  (attendu : w≈2, b≈1)")

# ============================================================
# 2. Implémentation SCIKIT-LEARN
#    Note : Le Perceptron sklearn est conçu pour la classification.
#    Pour la régression, on utilise SGDRegressor qui est l'équivalent.
# ============================================================
from sklearn.linear_model import SGDRegressor

sgd_reg = SGDRegressor(max_iter=1000, tol=1e-4, learning_rate='constant',
                        eta0=0.01, random_state=42)
sgd_reg.fit(X_train, y_train)
y_pred_sk = sgd_reg.predict(X_test)
mse_sk = mean_squared_error(y_test, y_pred_sk)

print("\n" + "=" * 50)
print("SCIKIT-LEARN (SGDRegressor ≡ Perceptron linéaire)")
print("=" * 50)
print(f"MSE  : {mse_sk:.4f}")
print(f"Poids appris : w={sgd_reg.coef_[0]:.4f}, b={sgd_reg.intercept_[0]:.4f}")

# ============================================================
# 3. Implémentation KERAS
# ============================================================
model = keras.Sequential([
    keras.layers.Dense(1, activation='linear', input_shape=(1,))
])
model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01), loss='mse')
history = model.fit(X_train, y_train, epochs=500, verbose=0)
y_pred_keras = model.predict(X_test, verbose=0).flatten()
mse_keras = mean_squared_error(y_test, y_pred_keras)
w_keras, b_keras = model.layers[0].get_weights()

print("\n" + "=" * 50)
print("KERAS")
print("=" * 50)
print(f"MSE  : {mse_keras:.4f}")
print(f"Poids appris : w={w_keras[0][0]:.4f}, b={b_keras[0]:.4f}")

# ============================================================
# Visualisations
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

methods = [
    ("From Scratch", X_test, y_pred_scratch),
    ("Scikit-learn", X_test, y_pred_sk),
    ("Keras",        X_test, y_pred_keras),
]

for ax, (title, Xt, yp) in zip(axes, methods):
    ax.scatter(X_train, y_train, alpha=0.4, label='Train', s=15)
    ax.scatter(Xt, y_test, alpha=0.4, label='Test', s=15, color='orange')
    sort_idx = np.argsort(Xt.flatten())
    ax.plot(Xt.flatten()[sort_idx], yp[sort_idx], 'r-', lw=2, label='Prédiction')
    ax.set_title(f"{title}\nMSE = {mean_squared_error(y_test, yp):.4f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(fontsize=8)

plt.suptitle("Exercice 3 – Régression linéaire y = 2x + 1")
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/ex3_regression.png", dpi=120)
plt.show()

# Courbe de perte (from scratch)
plt.figure(figsize=(6, 3))
plt.plot(p_reg.mse_history)
plt.title("Convergence MSE – From Scratch")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.grid(True)
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/ex3_convergence.png", dpi=120)
plt.show()
