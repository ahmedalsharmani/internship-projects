import numpy as np
import argparse
import matplotlib.pyplot as plt
import cv2
from collections import deque
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# =========================================================
# ✅ CORRECT FER2013 LABEL ORDER (ALPHABETICAL)
# =========================================================
emotion_labels = [
    'Angry',
    'Disgust',
    'Fear',
    'Happy',
    'Neutral',
    'Sad',
    'Surprise'
]

# =========================================================
# CLI ARGUMENTS
# =========================================================
ap = argparse.ArgumentParser()
ap.add_argument("--mode", help="train/display")
ap.add_argument("--epochs", type=int)
ap.add_argument("--batch_size", type=int)
ap.add_argument("--augment", action='store_true')
args = ap.parse_args()

mode = args.mode

# =========================================================
# PLOT FUNCTION
# =========================================================
def plot_model_history(model_history):
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))

    axs[0].plot(model_history.history['accuracy'])
    axs[0].plot(model_history.history['val_accuracy'])
    axs[0].set_title('Model Accuracy')
    axs[0].legend(['train', 'val'])

    axs[1].plot(model_history.history['loss'])
    axs[1].plot(model_history.history['val_loss'])
    axs[1].set_title('Model Loss')
    axs[1].legend(['train', 'val'])

    plt.savefig("plot.png")
    plt.show()

# =========================================================
# MODEL DEFINITION
# =========================================================
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    Flatten(),
    Dense(1024, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')
])

# =========================================================
# TRAIN MODE
# =========================================================
if mode == "train":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    train_dir = os.path.join(BASE_DIR, 'data', 'train')
    val_dir   = os.path.join(BASE_DIR, 'data', 'test')

    batch_size = args.batch_size or 64
    epochs = args.epochs or 50

    if args.augment:
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True
        )
    else:
        train_datagen = ImageDataGenerator(rescale=1./255)

    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=(48, 48),
        batch_size=batch_size,
        color_mode='grayscale',
        class_mode='categorical'
    )

    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=(48, 48),
        batch_size=batch_size,
        color_mode='grayscale',
        class_mode='categorical'
    )

    model.compile(
        optimizer=Adam(learning_rate=3e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    checkpoint = ModelCheckpoint(
        'model.keras',
        monitor='val_accuracy',
        save_best_only=True
    )

    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )

    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=[checkpoint, reduce_lr]
    )

    plot_model_history(history)

# =========================================================
# DISPLAY MODE (WEBCAM)
# =========================================================
elif mode == "display":
    model = load_model('model.keras')

    cv2.ocl.setUseOpenCL(False)

    cap = cv2.VideoCapture(0)
    facecasc = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

    # 🔥 TEMPORAL SMOOTHING
    emotion_window = deque(maxlen=10)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = facecasc.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y-40), (x+w, y+h+10), (255, 0, 0), 2)

            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (48, 48))
            roi = roi / 255.0
            roi = np.reshape(roi, (1, 48, 48, 1))

            preds = model.predict(roi, verbose=0)[0]

            # 🔥 TEMPERATURE SCALING
            temperature = 1.8
            preds = np.exp(np.log(preds + 1e-8) / temperature)
            preds = preds / np.sum(preds)

            emotion_window.append(preds)
            avg_preds = np.mean(emotion_window, axis=0)

            idx = np.argmax(avg_preds)
            emotion = emotion_labels[idx]
            confidence = avg_preds[idx]

            print("RAW:", avg_preds)
            print("Emotion:", emotion, "Confidence:", confidence)

            cv2.putText(
                frame,
                f"{emotion} ({confidence:.2f})",
                (x+20, y-50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )

        cv2.imshow("Emotion Detection", cv2.resize(frame, (1200, 800)))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
