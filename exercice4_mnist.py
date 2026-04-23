# ============================================================
# TP N°1 – SLP | Exercice 4 : Classification MNIST
# TDIA2-S4 / 2025-26
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron as SKPerceptron
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import tensorflow as tf
from tensorflow import keras

# ============================================================
# Chargement MNIST – sous-ensemble pour simplifier
# ============================================================
print("Chargement de MNIST...")
mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
X_all, y_all = mnist.data, mnist.target.astype(int)

# Sous-ensemble : 10 000 exemples pour l'entraînement, 2 000 pour le test
X_sub = X_all[:12000]
y_sub = y_all[:12000]

X_train, X_test, y_train, y_test = train_test_split(
    X_sub, y_sub, test_size=2000, random_state=42
)

# Normalisation (0-255 → 0-1)
X_train_norm = X_train / 255.0
X_test_norm  = X_test  / 255.0

print(f"Entraînement : {X_train_norm.shape}, Test : {X_test_norm.shape}")

# Quelques exemples
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flatten()):
    ax.imshow(X_train[i].reshape(28, 28), cmap='gray')
    ax.set_title(f"Label: {y_train[i]}")
    ax.axis('off')
plt.suptitle("Quelques exemples MNIST")
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/ex4_mnist_samples.png", dpi=100)
plt.show()

# ============================================================
# 1. Implémentation FROM SCRATCH
#    (Perceptron multi-classe = One-vs-All)
# ============================================================
class PerceptronOvA:
    """Perceptron One-vs-All pour la classification multi-classe."""
    def __init__(self, lr=0.01, n_epochs=10):
        self.lr = lr
        self.n_epochs = n_epochs
        self.classes = None

    def _step(self, z):
        return 1 if z >= 0 else 0

    def fit(self, X, y):
        self.classes = np.unique(y)
        n_features = X.shape[1]
        self.weights = np.zeros((len(self.classes), n_features))
        self.biases  = np.zeros(len(self.classes))

        for epoch in range(self.n_epochs):
            print(f"  Epoch {epoch+1}/{self.n_epochs}")
            for xi, yi in zip(X, y):
                for k, c in enumerate(self.classes):
                    y_bin = 1 if yi == c else 0
                    z = np.dot(xi, self.weights[k]) + self.biases[k]
                    pred = self._step(z)
                    err  = y_bin - pred
                    self.weights[k] += self.lr * err * xi
                    self.biases[k]  += self.lr * err

    def predict(self, X):
        scores = X @ self.weights.T + self.biases
        return self.classes[np.argmax(scores, axis=1)]

print("\n" + "=" * 50)
print("FROM SCRATCH (One-vs-All) – peut prendre quelques minutes")
print("=" * 50)
p_ova = PerceptronOvA(lr=0.001, n_epochs=5)
p_ova.fit(X_train_norm, y_train)
y_pred_scratch = p_ova.predict(X_test_norm)
acc_scratch = accuracy_score(y_test, y_pred_scratch)
print(f"Précision : {acc_scratch * 100:.2f}%")

# ============================================================
# 2. Implémentation SCIKIT-LEARN
# ============================================================
print("\n" + "=" * 50)
print("SCIKIT-LEARN")
print("=" * 50)
clf_sk = SKPerceptron(max_iter=50, tol=1e-3, random_state=42, n_jobs=-1)
clf_sk.fit(X_train_norm, y_train)
y_pred_sk = clf_sk.predict(X_test_norm)
acc_sk = accuracy_score(y_test, y_pred_sk)
print(f"Précision : {acc_sk * 100:.2f}%")

# ============================================================
# 3. Implémentation KERAS
# ============================================================
print("\n" + "=" * 50)
print("KERAS")
print("=" * 50)
model = keras.Sequential([
    keras.layers.Dense(10, activation='softmax', input_shape=(784,))
])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
history = model.fit(X_train_norm, y_train, epochs=20,
                    batch_size=256, verbose=1,
                    validation_data=(X_test_norm, y_test))
y_pred_keras = np.argmax(model.predict(X_test_norm, verbose=0), axis=1)
acc_keras = accuracy_score(y_test, y_pred_keras)
print(f"Précision finale : {acc_keras * 100:.2f}%")

# ============================================================
# Résumé et matrice de confusion (Keras)
# ============================================================
print("\n" + "=" * 50)
print("RÉSUMÉ")
print("=" * 50)
print(f"From Scratch : {acc_scratch * 100:.2f}%")
print(f"Scikit-learn : {acc_sk * 100:.2f}%")
print(f"Keras        : {acc_keras * 100:.2f}%")

fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred_keras)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(ax=ax, colorbar=False)
ax.set_title("Matrice de confusion – Keras (MNIST)")
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/ex4_confusion_matrix.png", dpi=100)
plt.show()

# Courbes apprentissage Keras
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title("Accuracy par epoch")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.grid()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title("Loss par epoch")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid()

plt.suptitle("Exercice 4 – Courbes d'apprentissage MNIST (Keras)")
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/ex4_learning_curves.png", dpi=100)
plt.show()

print("""
[Discussion – Limitations du Perceptron sur MNIST]
- Le Perceptron simple (couche unique linéaire) est limité pour des données complexes comme MNIST.
- Il ne peut capturer que des relations linéaires entre pixels et classes.
- Les images MNIST ont des invariances (rotations, translations) qu'un Perceptron ne peut pas modéliser.
- Les CNNs (Convolutional Neural Networks) sont bien mieux adaptés à la reconnaissance d'images.
- Malgré tout, la version Keras (1 couche Dense softmax) atteint ~90% ce qui reste correct.
""")
