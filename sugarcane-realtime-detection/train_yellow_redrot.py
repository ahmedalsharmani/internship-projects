import os
import tensorflow as tf
from tensorflow import keras

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

TRAIN_DIR = "data/train"
VAL_DIR = "data/val"
TEST_DIR = "data/test"

MODEL_OUT = os.path.join("models", "yellow_vs_redrot.keras")

# Fixed order (important!)
BINARY_CLASSES = ["RedRot", "Yellow"]  # 0=RedRot, 1=Yellow

def make_ds(directory, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        directory,
        class_names=BINARY_CLASSES,      # take only these folders
        label_mode="int",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED if shuffle else None,
    )

def main():
    print("TF:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))

    train_ds = make_ds(TRAIN_DIR, shuffle=True)
    val_ds = make_ds(VAL_DIR, shuffle=False)

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)

    # Stronger color augment helps Yellow vs RedRot separation
    data_aug = keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(0.08),
            keras.layers.RandomZoom(0.10),
            keras.layers.RandomContrast(0.15),
            keras.layers.RandomBrightness(0.15),
        ],
        name="aug",
    )

    base = keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    )
    base.trainable = False

    inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = data_aug(inputs)
    x = keras.applications.efficientnet.preprocess_input(x)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.25)(x)
    outputs = keras.layers.Dense(1, activation="sigmoid")(x)  # binary

    model = keras.Model(inputs, outputs)
    print("Built binary model ✅  (0=RedRot, 1=Yellow)")

    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(MODEL_OUT, monitor="val_accuracy", save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    ]

    print("\n🚀 Training binary (Yellow vs RedRot)...")
    model.fit(train_ds, validation_data=val_ds, epochs=12, callbacks=callbacks)

    # Fine-tune a bit
    print("\n🔧 Fine-tuning last layers...")
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )

    model.fit(train_ds, validation_data=val_ds, epochs=6, callbacks=callbacks)

    model.save(MODEL_OUT)
    print("\n✅ Saved:", MODEL_OUT)

if __name__ == "__main__":
    main()
