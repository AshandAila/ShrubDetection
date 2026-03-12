import tensorflow as tf 
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D, Input
from tensorflow.keras.layers import ReLU
from tensorflow.keras.layers import Softmax
from tensorflow.keras.activations import sigmoid
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam,Nadam
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Flatten,Dropout
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.applications import MobileNet, VGG19
from keras.regularizers import l1, l2
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.utils import load_img, img_to_array
from tensorflow.keras import regularizers
from tensorflow.keras.regularizers import l1, l2
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras import layers, models
import tensorflow_model_optimization as tfmot
import numpy as np
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array




dataset = r"..\ShrubDetection\shrubs.v1i.tensorflow"  

label=[]
image_paths=[]  

# First, collect all image paths and labels
for train_folder in os.listdir(dataset):
    train_path = os.path.join(dataset, train_folder)
    if not os.path.isdir(train_path):
        continue

    for image_file in os.listdir(train_path):
        image_path = os.path.join(train_path, image_file)
        if not os.path.isfile(image_path):
            continue
        if image_file.lower().endswith(('.jpg','.jpeg','.webp')):
            label.append(train_folder)
            image_paths.append(image_path)

print(f"images:{len(image_paths)}")
print(f"labels:{set(label)}")
print(f"Number of labels: {len(label)}")

train_datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
    fill_mode='nearest'
)
train_generator = train_datagen.flow_from_directory(
    r"..\ShrubDetection\shrubs.v1i.tensorflow",
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical'
)
val_datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
    fill_mode='nearest'
)
valid_generator = train_datagen.flow_from_directory(
    r"..\ShrubDetection\shrubs.v1i.tensorflow",
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical'
)

loaded_images = []
loaded_labels = []  # To store corresponding labels

for i, img_path in enumerate(image_paths):  # Changed variable name to avoid confusion
    if img_path.lower().endswith(('.jpg','.webp','.jpeg','.avif', '.png')):
        img = load_img(img_path, target_size=(64,64), color_mode="rgb")
        img = img_to_array(img)/255.0
        loaded_images.append(img)
        loaded_labels.append(label[i])  # Store corresponding label

# Fix 4: Convert to numpy arrays
images_array = np.array(loaded_images)
labels_array = np.array(loaded_labels)

print(f"Loaded images: {len(loaded_images)}")
print(f"Loaded labels: {len(loaded_labels)}")
print(f"Unique labels: {np.unique(labels_array)}")


model = Sequential([
    Conv2D(16, (3,3), activation='relu', input_shape=(64,64, 3)),
    MaxPooling2D(2,2),
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(train_generator.class_indices), activation='softmax')
    ])
    
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
    )
    
model.summary()
    
    # Train
history = model.fit(
    train_generator,
    validation_data=valid_generator,
    epochs=20
    )


quantize_aware_model = tf.keras.models.clone_model(model)
quantize_aware_model.set_weights(model.get_weights())

quantize_aware = tfmot.quantization.keras.quantize_model(quantize_aware_model)

quantize_aware.compile(
    optimizer = 'Adam',
    loss = 'BinaryCrossentropy',
    metrics = ['Accuracy']
)

history = model.fit(
    train_generator,
    validation_data=valid_generator,
    epochs=20
    )

converter = tf.lite.TFLiteConverter.from_keras_model(quantize_aware_model)
converter.optimization = [tf.lite.Optimize.DEFAULT]
converter.represantative_dataset = represantative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()


with open('tinyml_arduino_model.tflite', 'wb') as f:
    f.write(tflite_model)

# Check size
import os
size_kb = os.path.getsize('tinyml_arduino_model.tflite') / 1024
print(f"Final model size: {size_kb:.2f} KB")

