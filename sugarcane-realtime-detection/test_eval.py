import tensorflow as tf
from tensorflow import keras
import os

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

TEST_DIR = "data/test"
MODEL_PATH = os.path.join("models", "sugarcane_efficientnet.keras")

def main():
    print("TensorFlow:", tf.__version__)
    print("Loading model:", MODEL_PATH)

    model = keras.models.load_model(MODEL_PATH)

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        label_mode="int",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    loss, acc = model.evaluate(test_ds, verbose=1)
    print("\n✅ TEST RESULTS")
    print("Test loss:", loss)
    print("Test accuracy:", acc)

if __name__ == "__main__":
    main()
