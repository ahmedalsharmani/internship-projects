import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import confusion_matrix, classification_report
import shutil

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

MODEL_PATH = "models/sugarcane_efficientnet.keras"
LABELS_PATH = "models/class_names.json"
TEST_DIR = "data/test"

OUT_DIR = "analysis"
CONFUSED_DIR = os.path.join(OUT_DIR, "confused_yellow_redrot")

def load_class_names():
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def make_dataset():
    ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        label_mode="int",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    return ds

def list_image_paths_in_order(root_dir, class_names):
    # IMPORTANT: image_dataset_from_directory sorts classes alphabetically by folder name,
    # and lists files in alphanumeric order. We'll mimic that.
    paths = []
    for cls in class_names:
        cls_dir = os.path.join(root_dir, cls)
        files = sorted([f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg",".jpeg",".png",".webp"))])
        paths.extend([os.path.join(cls_dir, f) for f in files])
    return paths

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CONFUSED_DIR, exist_ok=True)

    class_names = load_class_names()
    print("Classes:", class_names)

    model = keras.models.load_model(MODEL_PATH)
    test_ds = make_dataset()

    # Collect y_true and y_pred
    y_true = []
    y_pred = []

    for x, y in test_ds:
        probs = model.predict(x, verbose=0)
        preds = np.argmax(probs, axis=1)
        y_true.extend(y.numpy().tolist())
        y_pred.extend(preds.tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix (rows=true, cols=pred):")
    print(cm)

    # Per-class report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    # Save matrix to file
    cm_path = os.path.join(OUT_DIR, "confusion_matrix.npy")
    np.save(cm_path, cm)
    print("Saved:", cm_path)

    # Export Yellow <-> RedRot mistakes (copy images)
    # Find indices based on class names
    try:
        idx_yellow = class_names.index("Yellow")
        idx_redrot = class_names.index("RedRot")
    except ValueError:
        print("\n❌ Could not find 'Yellow' or 'RedRot' in class_names.json")
        return

    all_paths = list_image_paths_in_order(TEST_DIR, class_names)
    if len(all_paths) != len(y_true):
        print("\n⚠️ Paths count != labels count.")
        print("paths:", len(all_paths), "labels:", len(y_true))
        print("Still continuing, but exported files may mismatch.")
    n = min(len(all_paths), len(y_true))

    # Clear old exports
    for f in os.listdir(CONFUSED_DIR):
        fp = os.path.join(CONFUSED_DIR, f)
        if os.path.isfile(fp):
            os.remove(fp)

    export_count = 0
    for i in range(n):
        t = int(y_true[i])
        p = int(y_pred[i])

        # Yellow predicted as RedRot
        if t == idx_yellow and p == idx_redrot:
            src = all_paths[i]
            dst = os.path.join(CONFUSED_DIR, f"TRUE_Yellow__PRED_RedRot__{os.path.basename(src)}")
            shutil.copy2(src, dst)
            export_count += 1

        # RedRot predicted as Yellow
        if t == idx_redrot and p == idx_yellow:
            src = all_paths[i]
            dst = os.path.join(CONFUSED_DIR, f"TRUE_RedRot__PRED_Yellow__{os.path.basename(src)}")
            shutil.copy2(src, dst)
            export_count += 1

    print(f"\n✅ Exported Yellow<->RedRot confused images: {export_count}")
    print("Folder:", CONFUSED_DIR)

if __name__ == "__main__":
    main()
