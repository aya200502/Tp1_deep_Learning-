# ============================================================
# TP N°1 – SLP | Exercice 5 : Segmentation avec make_blobs
# TDIA2-S4 / 2025-26
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron as SKPerceptron
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
import tensorflow as tf
from tensorflow import keras

# ============================================================
# 1. Génération des données avec 3 centres
# ============================================================
X_full, y_full = make_blobs(n_samples=600, centers=3,
                             cluster_std=1.2, random_state=42)

plt.figure(figsize=(6, 5))
colors = ['#e74c3c', '#2ecc71', '#3498db']
for i in range(3):
    mask = y_full == i
    plt.scatter(X_full[mask, 0], X_full[mask, 1],
                c=colors[i], label=f"Cluster {i}", edgecolors='k', s=40)
plt.title("Données brutes – 3 clusters (make_blobs)")
plt.xlabel("Feature 1"); plt.ylabel("Feature 2"); plt.legend()
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/ex5_blobs_raw.png", dpi=120)
plt.show()

# ============================================================
# 2. Prétraitement – Binaire (clusters 0 et 1 pour le Perceptron)
# ============================================================
# Sélection des deux premiers clusters pour le Perceptron
mask_01 = y_full < 2
X_bin = X_full[mask_01]
y_bin = y_full[mask_01]   # 0 ou 1

scaler = StandardScaler()
X_bin_sc = scaler.fit_transform(X_bin)

X_train, X_test, y_train, y_test = train_test_split(
    X_bin_sc, y_bin, test_size=0.2, random_state=42
)

# ============================================================
# 3a. Perceptron FROM SCRATCH
# ============================================================
class PerceptronScratch:
    def __init__(self, lr=0.01, n_epochs=200):
        self.lr = lr
        self.n_epochs = n_epochs

    def _step(self, z):
        return 1 if z >= 0 else 0

    def fit(self, X, y):
        self.w = np.zeros(X.shape[1])
        self.b = 0
        for _ in range(self.n_epochs):
            for xi, yi in zip(X, y):
                pred = self._step(np.dot(xi, self.w) + self.b)
                err  = yi - pred
                self.w += self.lr * err * xi
                self.b += self.lr * err

    def predict(self, X):
        return np.array([self._step(np.dot(x, self.w) + self.b) for x in X])

p_scratch = PerceptronScratch()
p_scratch.fit(X_train, y_train)
y_pred_scratch = p_scratch.predict(X_test)
acc_scratch = accuracy_score(y_test, y_pred_scratch)
print(f"From Scratch – Précision : {acc_scratch * 100:.2f}%")

# ============================================================
# 3b. Perceptron SCIKIT-LEARN
# ============================================================
clf_sk = SKPerceptron(max_iter=1000, tol=1e-3, random_state=42)
clf_sk.fit(X_train, y_train)
y_pred_sk = clf_sk.predict(X_test)
acc_sk = accuracy_score(y_test, y_pred_sk)
print(f"Scikit-learn – Précision : {acc_sk * 100:.2f}%")

# ============================================================
# 3c. Perceptron KERAS
# ============================================================
model = keras.Sequential([
    keras.layers.Dense(1, activation='sigmoid', input_shape=(2,))
])
model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01),
              loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=300, verbose=0)
y_pred_keras = (model.predict(X_test, verbose=0) >= 0.5).astype(int).flatten()
acc_keras = accuracy_score(y_test, y_pred_keras)
print(f"Keras – Précision : {acc_keras * 100:.2f}%")

# ============================================================
# Visualisation frontières de décision (Perceptrons)
# ============================================================
def plot_boundary(ax, predict_fn, X_data, y_data, title):
    xx, yy = np.meshgrid(np.linspace(X_data[:, 0].min() - 0.5, X_data[:, 0].max() + 0.5, 300),
                         np.linspace(X_data[:, 1].min() - 0.5, X_data[:, 1].max() + 0.5, 300))
    Z = predict_fn(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlGn')
    for cls, color in zip([0, 1], ['#e74c3c', '#2ecc71']):
        mask = y_data == cls
        ax.scatter(X_data[mask, 0], X_data[mask, 1], c=color,
                   edgecolors='k', s=40, label=f"Cluster {cls}")
    ax.set_title(title)
    ax.legend(fontsize=8)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
plot_boundary(axes[0], p_scratch.predict, X_bin_sc, y_bin, f"From Scratch\nAcc={acc_scratch*100:.1f}%")
plot_boundary(axes[1], clf_sk.predict,    X_bin_sc, y_bin, f"Scikit-learn\nAcc={acc_sk*100:.1f}%")
plot_boundary(axes[2],
              lambda X: (model.predict(X, verbose=0) >= 0.5).astype(int).flatten(),
              X_bin_sc, y_bin, f"Keras\nAcc={acc_keras*100:.1f}%")
plt.suptitle("Exercice 5 – Frontières de décision Perceptron (Clusters 0 et 1)")
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/ex5_perceptron_boundaries.png", dpi=120)
plt.show()

# ============================================================
# 4. Segmentation avec KMeans (3 clusters)
# ============================================================
X_full_sc = scaler.fit_transform(X_full)   # standardiser sur tout le dataset
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X_full_sc)
y_kmeans = kmeans.labels_

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Clusters vrais
for i in range(3):
    mask = y_full == i
    axes[0].scatter(X_full[mask, 0], X_full[mask, 1],
                    c=colors[i], label=f"Cluster réel {i}", edgecolors='k', s=30)
axes[0].set_title("Clusters réels (make_blobs)")
axes[0].legend(fontsize=8)

# Clusters KMeans
km_colors = ['#e74c3c', '#2ecc71', '#3498db']
for i in range(3):
    mask = y_kmeans == i
    axes[1].scatter(X_full_sc[mask, 0], X_full_sc[mask, 1],
                    c=km_colors[i], label=f"KMeans {i}", edgecolors='k', s=30)
centers = kmeans.cluster_centers_
axes[1].scatter(centers[:, 0], centers[:, 1], c='black', marker='X', s=200, zorder=10, label='Centroïdes')
axes[1].set_title("Segmentation KMeans (k=3)")
axes[1].legend(fontsize=8)

plt.suptitle("Exercice 5 – Comparaison Clusters réels vs KMeans")
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/ex5_kmeans.png", dpi=120)
plt.show()

# ============================================================
# 5. Analyse et comparaison
# ============================================================
print("""
============================================================
ANALYSE – Exercice 5
============================================================

Méthodes supervisées (Perceptron) :
  - Nécessite des étiquettes (labels) pour s'entraîner.
  - Apprend une frontière de décision linéaire entre 2 classes.
  - Bonne précision si les classes sont linéairement séparables.
  - From Scratch, Sklearn et Keras donnent des résultats similaires.

Méthodes non supervisées (KMeans) :
  - Pas d'étiquettes nécessaires – découvre les groupes automatiquement.
  - Basé sur la minimisation de la distance intra-cluster.
  - Peut segmenter 3 groupes simultanément (pas limité au binaire).
  - Sensible à l'initialisation des centroïdes et au choix de k.

Conclusion :
  - Le Perceptron est adapté quand on dispose de données annotées et que
    les classes sont (presque) linéairement séparables.
  - KMeans est utile pour l'exploration de données non étiquetées et peut
    gérer plusieurs groupes naturellement.
============================================================
""")
