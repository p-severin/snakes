"""One-time script to convert legacy Keras 2 H5 models to Keras 3 format.

Rebuilds the model architecture from code and loads weights from H5 files.
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import h5py
from keras import Sequential
from keras.layers import BatchNormalization, Conv2D, Dense, Dropout, Flatten, MaxPool2D


def build_species_model(input_shape=(64, 64, 3)):
    model = Sequential()
    model.add(Conv2D(filters=8, kernel_size=3, padding="same", activation="relu", input_shape=input_shape))
    model.add(Conv2D(filters=8, kernel_size=3, padding="same", activation="relu"))
    model.add(BatchNormalization())
    model.add(MaxPool2D())
    model.add(Conv2D(filters=16, kernel_size=3, padding="same", activation="relu"))
    model.add(Conv2D(filters=16, kernel_size=3, padding="same", activation="relu"))
    model.add(BatchNormalization())
    model.add(MaxPool2D())
    model.add(Flatten())
    model.add(Dropout(0.3))
    model.add(Dense(64, activation="relu"))
    model.add(Dropout(0.2))
    model.add(Dense(32, activation="relu"))
    model.add(Dropout(0.2))
    model.add(Dense(3, activation="softmax"))
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["categorical_accuracy"])
    return model


def convert(h5_path: str) -> None:
    keras_path = os.path.splitext(h5_path)[0] + ".keras"
    print(f"Converting {h5_path} -> {keras_path}")

    model = build_species_model()
    model.load_weights(h5_path)
    model.save(keras_path)

    print(f"  OK ({os.path.getsize(keras_path)} bytes)")


if __name__ == "__main__":
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output/models")
    h5_files = sorted(f for f in os.listdir(models_dir) if f.endswith(".h5"))
    if not h5_files:
        print("No .h5 files found in", models_dir)
        raise SystemExit(1)
    for f in h5_files:
        convert(os.path.join(models_dir, f))
    print("Done.")
