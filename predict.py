import tensorflow as tf
import numpy as np
import cv2
import sys
import os

model = tf.keras.models.load_model("garbage_classifier.h5")

categories = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

# 👇 PUT YOUR IMAGE FULL PATH HERE
img_path = r"C:\Users\sharau jagtap\OneDrive\Desktop\Garbage_Classification_CNN\test.jpg"

# Check file exists
if not os.path.exists(img_path):
    print("ERROR: Image path does not exist!")
    sys.exit()

img = cv2.imread(img_path)

if img is None:
    print("ERROR: Image could not be read by OpenCV!")
    sys.exit()

img = cv2.resize(img, (128, 128))
img = img / 255.0
img = np.reshape(img, (1, 128, 128, 3))

prediction = model.predict(img)
result = categories[np.argmax(prediction)]

print("Predicted Class:", result)
