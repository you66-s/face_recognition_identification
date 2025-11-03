import os
import warnings
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Model, load_model
import matplotlib.pyplot as plt
from mtcnn.mtcnn import MTCNN
import cv2
import numpy as np

# -----------------------
# Nettoyage des logs
# -----------------------
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # supprime INFO/WARNING TF
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # optionnel
warnings.filterwarnings("ignore", category=UserWarning, module="lz4", append=True)
warnings.filterwarnings("ignore", category=DeprecationWarning)

tf.get_logger().setLevel('ERROR')  # supprime logs supplémentaires

# -----------------------
# Chargement MTCNN
# -----------------------
print("Chargement du détecteur de visage MTCNN...")
mtcnn_detector = MTCNN()
print("Détecteur MTCNN chargé.")

# -----------------------
# Pré-traitement visage
# -----------------------
def detect_and_preprocess_face(file_path):
    # Lire l'image (BGR)
    pixels = cv2.imread(file_path)
    if pixels is None:
        print(f"Impossible de lire l'image {file_path}")
        return None

    pixels_rgb = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
    results = mtcnn_detector.detect_faces(pixels_rgb)
    
    if len(results) == 0:
        print(f"Aucun visage détecté dans {file_path}")
        return None

    x1, y1, width, height = results[0]['box']
    x1, y1 = abs(x1), abs(y1)
    x2, y2 = x1 + width, y1 + height

    face_crop = pixels_rgb[y1:y2, x1:x2]
    img = tf.convert_to_tensor(face_crop, dtype=tf.float32)
    img = tf.image.resize(img, [160, 160])
    img = (img - 127.5) / 127.5  # normalisation [-1,1]
    img = tf.expand_dims(img, axis=0)
    return img
def show_preprocessed_image(tensor_image, title="Image Pré-traitée"):
    """
    Prend le tenseur de sortie (batch_size=1, normalisé [-1, 1])
    et l'affiche correctement avec Matplotlib.
    """
    # 1. Retirer la dimension du batch (de (1, 160, 160, 3) à (160, 160, 3))
    img_squeezed = tf.squeeze(tensor_image, axis=0)
    
    # 2. Inverser la standardisation (de [-1, 1] à [0, 255])
    img_unstandardized = (img_squeezed * 127.5) + 127.5
    
    # 3. Convertir en NumPy uint8 (ce que Matplotlib attend)
    img_display = img_unstandardized.numpy().astype('uint8')
    
    # 4. Afficher l'image
    plt.imshow(img_display)
    plt.title(title)
    plt.axis('off') # Cache les axes
    plt.show()
# -----------------------
# Chargement modèle MobileNet
# -----------------------
class L2Normalization(tf.keras.layers.Layer):
    def __init__(self, axis=-1, epsilon=1e-10, **kwargs):
        super(L2Normalization, self).__init__(**kwargs)
        self.axis = axis
        self.epsilon = epsilon

    def call(self, inputs):
        return tf.math.l2_normalize(inputs, axis=self.axis, epsilon=self.epsilon)

custom_objects_dict = {
    'L2Normalization': L2Normalization
}

print("Chargement du modèle...")
embedding_model = load_model(r'saved_models\mobileNet_face_recognition.h5', custom_objects=custom_objects_dict, compile=False)
print("Modèle chargé avec succès.")


# -----------------------
# Test reconnaissance
# -----------------------
image_path_1 = r"Testing_images\Mohamed-Mehdi-Bensaid.jpg"
image_path_2 = r"Testing_images\AmineBensaid0.jpg"
THRESHOLD = 1.0137

processed_img1 = detect_and_preprocess_face(image_path_1)
processed_img2 = detect_and_preprocess_face(image_path_2)

if processed_img1 is not None:
    print(f"Affichage de l'image 1 pré-traitée (ce que le modèle voit)...")
    # AFFICHER L'IMAGE 1
    show_preprocessed_image(processed_img1, title="Image 1 Pré-traitée")

# 2. Traiter la deuxième image
processed_img2 = detect_and_preprocess_face(image_path_2)
if processed_img2 is not None:
    print(f"Affichage de l'image 2 pré-traitée (ce que le modèle voit)...")
    # AFFICHER L'IMAGE 2
    show_preprocessed_image(processed_img2, title="Image 2 Pré-traitée")

# Model inference
if processed_img1 is None or processed_img2 is None:
    print("visage n'a pas pu être détecté.")
else:
    print("Calcul des embedding pour les images...")
    embedding_1 = embedding_model.predict(processed_img1, verbose=0)
    embedding_2 = embedding_model.predict(processed_img2, verbose=0)
    distance = np.sum(np.square(embedding_1 - embedding_2))
    
    print(f"Distance calculée: {distance:.4f}")
    print(f"Seuil de décision: {THRESHOLD:.4f}")

    if distance < THRESHOLD:
        print("Résultat: C'est la même personne.")
    else:
        print("Résultat: Ce sont des personnes Differentes.")
