import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
import matplotlib.pyplot as plt

model = tf.keras.models.load_model('emnist_model.h5')


(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train/255.0, x_test/255.0

model = Sequential([
    Flatten(inout_shape = (28,28)),
    Dense(128, activation = 'relu'),
    Dense(10, activation = 'softmax')
])

model.compile(optimizer = 'adam', loss = 'sparse_categorical_crossentropy', metrics = ['accuracy'])
model.fit(x_train, y_train, epochs=5, validation_data = (x_test, y_test))

def predict_digit(image_path):
    image = cv2.imread(image_path, cvs.IMREAD_GRAYSCALE)
    image = cv2.resize(image, (28,28))
    image = image / 255.0
    image = image.reshape(1, 28, 28)
    prediction = np.argmax(model.prediction(image))
    print(f"Predicted Digit: {prediction}")

predict_digit('0.png')