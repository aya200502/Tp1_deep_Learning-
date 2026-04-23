# Import des bibliothèques
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist

# 1️⃣ Charger le dataset MNIST
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# 2️⃣ Dimensions du dataset
print("Forme de X_train :", X_train.shape)  # (60000, 28, 28)
print("Forme de y_train :", y_train.shape)  # (60000,)
print("Forme de X_test :", X_test.shape)    # (10000, 28, 28)
print("Forme de y_test :", y_test.shape)    # (10000,)

# 3️⃣ Visualiser quelques images
plt.figure(figsize=(10,4))
for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(X_train[i], cmap='gray')
    plt.title(f"Label: {y_train[i]}")
    plt.axis('off')
plt.show()

# 4️⃣ Inspecter le contenu d’une image
print("Premier image (matrice de pixels) :\n", X_train[0])
print("Label correspondant :", y_train[0])