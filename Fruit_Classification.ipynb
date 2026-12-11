
# ==============================================
# FRUIT IMAGE CLASSIFICATION USING CNN
# ==============================================

# 1. IMPORT LIBRARIES

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras import models, layers
from google.colab import files


# 2. DEFINE FRUIT CLASSES AND DATASET PATHS

ClassNames = ["apple", "banana", "mango", "orange", "grape"]

train_path = "/content/train"
test_path = "/content/test"


# 3. LOAD TRAINING IMAGES

train_images = []
train_labels = []

for label, fruit in enumerate(ClassNames):

    folder = os.path.join(train_path, fruit)

    for file in os.listdir(folder):

        image_path = os.path.join(folder, file)

        image = cv2.imread(image_path)

        if image is not None:

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (64, 64))
            image = image / 255.0

            train_images.append(image)
            train_labels.append(label)

train_images = np.array(train_images)
train_labels = np.array(train_labels)

print("Training Images:", train_images.shape)
print("Training Labels:", train_labels.shape)


# 4. LOAD TESTING IMAGES

test_images = []
test_labels = []

for label, fruit in enumerate(ClassNames):

    folder = os.path.join(test_path, fruit)

    for file in os.listdir(folder):

        image_path = os.path.join(folder, file)

        image = cv2.imread(image_path)

        if image is not None:

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (64, 64))
            image = image / 255.0

            test_images.append(image)
            test_labels.append(label)

test_images = np.array(test_images)
test_labels = np.array(test_labels)

print("Testing Images:", test_images.shape)
print("Testing Labels:", test_labels.shape)


# 5. DISPLAY TRAINING IMAGES

plt.figure(figsize=(10, 5))

for i in range(min(5, len(train_images))):

    plt.subplot(1, 5, i + 1)

    plt.imshow(train_images[i])
    plt.title(ClassNames[train_labels[i]])
    plt.axis("off")

plt.show()


# 6. CREATE CNN MODEL

model = models.Sequential([

    layers.Input(shape=(64, 64, 3)),

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),

    layers.Flatten(),

    layers.Dense(64, activation='relu'),

    layers.Dense(5, activation='softmax')
])


# 7. COMPILE MODEL

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# 8. DISPLAY MODEL SUMMARY

model.summary()


# 9. TRAIN MODEL

history = model.fit(
    train_images,
    train_labels,
    epochs=20,
    batch_size=2,
    validation_data=(test_images, test_labels)
)


# 10. EVALUATE MODEL

loss, accuracy = model.evaluate(test_images, test_labels)

print("\nTest Loss:", loss)
print("Test Accuracy:", accuracy)
print("Test Accuracy (%):", accuracy * 100)


# 11. DISPLAY ACCURACY GRAPH

plt.figure(figsize=(8, 5))

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Testing Accuracy')

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Training and Testing Accuracy")

plt.legend()
plt.show()


# 12. DISPLAY LOSS GRAPH

plt.figure(figsize=(8, 5))

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Testing Loss')

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training and Testing Loss")

plt.legend()
plt.show()


# 13. SAVE TRAINED MODEL

model.save("FruitClassifierV1.keras")

print("Model saved successfully!")


# 14. CHECK SAVED MODEL

!ls -lh FruitClassifierV1.keras


# 15. LOAD SAVED MODEL

model = models.load_model("FruitClassifierV1.keras")

print("Model loaded successfully!")


# 16. PREDICT TEST IMAGES

plt.figure(figsize=(12, 5))

for i in range(min(5, len(test_images))):

    plt.subplot(1, 5, i + 1)

    image = test_images[i]

    prediction = model.predict(
        np.array([image]),
        verbose=0
    )

    index = np.argmax(prediction)

    actual = ClassNames[test_labels[i]]
    predicted = ClassNames[index]

    plt.imshow(image)
    plt.title("Actual: " + actual + "\nPredicted: " + predicted)
    plt.axis("off")

plt.tight_layout()
plt.show()


# 17. UPLOAD AND IDENTIFY A NEW FRUIT IMAGE

print("\nUpload a fruit image to identify it")

uploaded = files.upload()

for filename in uploaded.keys():

    image = cv2.imread(filename)

    if image is None:
        print("Invalid image. Please upload a valid image.")
        continue

    # Convert image into RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize image
    image = cv2.resize(image, (64, 64))

    # Normalize image
    image = image / 255.0

    # Prepare image for prediction
    image = np.array([image])

    # Predict fruit
    prediction = model.predict(image, verbose=0)

    # Find highest probability
    index = np.argmax(prediction)

    fruit = ClassNames[index]

    confidence = prediction[0][index] * 100

    # Display result
    print("\n========== RESULT ==========")

    print("Fruit Detected:", fruit.upper())

    print("Confidence:", round(confidence, 2), "%")

    print("============================")

    # Display uploaded image
    plt.figure(figsize=(5, 5))

    plt.imshow(image[0])

    plt.title(
        "Detected Fruit: " + fruit.upper() +
        "\nConfidence: " + str(round(confidence, 2)) + "%"
    )

    plt.axis("off")

    plt.show()


# ==============================================
# END OF FRUIT CLASSIFICATION PROJECT
# ==============================================
