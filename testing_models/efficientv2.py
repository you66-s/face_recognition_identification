import os
import warnings
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Model
from tensorflow.keras.models import load_model
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from mtcnn.mtcnn import MTCNN
import cv2
import numpy as np
from keras import config
config.enable_unsafe_deserialization()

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
# InceptionBlock pour le modèle
# -----------------------
def InceptionBlock(x, filters):
    f1, f3, f5 = filters
    path1 = layers.Conv2D(f1, (1,1), activation='relu', padding='same')(x)
    path2 = layers.Conv2D(f3[0], (1,1), activation='relu', padding='same')(x)
    path2 = layers.Conv2D(f3[1], (3,3), activation='relu', padding='same')(path2)
    path3 = layers.Conv2D(f5[0], (1,1), activation='relu', padding='same')(x)
    path3 = layers.Conv2D(f5[1], (5,5), activation='relu', padding='same')(path3)
    path4 = layers.MaxPooling2D((3,3), strides=1, padding='same')(x)
    path4 = layers.Conv2D(f1, (1,1), activation='relu', padding='same')(path4)
    return layers.concatenate([path1, path2, path3, path4])

def FaceNetLikeModel(input_shape=(160,160,3)):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(64, (7,7), strides=2, padding='same', activation='relu')(inputs)
    x = layers.MaxPooling2D((3,3), strides=2, padding='same')(x)
    # Inception blocks
    x = InceptionBlock(x, filters=[64, (96,128), (16,32)])
    x = InceptionBlock(x, filters=[128, (128,192), (32,96)])
    x = InceptionBlock(x, filters=[192, (96,208), (16,48)])
    x = InceptionBlock(x, filters=[160, (112,224), (24,64)])
    # Pooling et embeddings
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128)(x)
    # Normalisation L2
    outputs = layers.Lambda(lambda x: tf.math.l2_normalize(x, axis=1))(x)
    model = Model(inputs, outputs, name='Facenet_model')
    return model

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

# -----------------------
# Chargement modèle FaceNet
# -----------------------
# Layer custom L2 Normalization
IMG_SIZE = 160
EMBED_DIM = 128
class L2Normalization(layers.Layer):
    def call(self, inputs):
        return tf.nn.l2_normalize(inputs, axis=1)

def create_embedding_model_fixed():
    base = EfficientNetB0(include_top=False, weights='imagenet', pooling='avg',
                          input_shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Dense(EMBED_DIM)(base.output)
    x = L2Normalization(name="l2_norm")(x)
    model = models.Model(inputs=base.input, outputs=x)
    return model

embedding_model = create_embedding_model_fixed()
print("Chargement du modèle...")
embedding_model.load_weights(r"saved_models\facenet_efficientnet_model_fixed.keras", by_name=True)
print("Modèle chargé avec succès.")


# -----------------------
# Test reconnaissance
# -----------------------
image_path_1 = r"Testing_images\akhannouch.jpg"
image_path_2 = r"Testing_images\Lekjaa F.jpg"
THRESHOLD = 1

processed_img1 = detect_and_preprocess_face(image_path_1)
processed_img2 = detect_and_preprocess_face(image_path_2)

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
