from ultralytics import YOLO

def train_final_model():
    """
    Final production training for Plant Disease Detection
    Model: YOLOv8s
    Dataset: PlantDoc (object detection)
    """

    model = YOLO("yolov8s.pt")  # stronger backbone

    model.train(
        data="data/PlantDoc/data.yaml",
        epochs=120,
        imgsz=640,
        batch=8,
        device=0,          # GPU
        workers=4,
        project="runs",
        name="plantdoc_FINAL",
        patience=30,        # early stopping
        pretrained=True
    )


if __name__ == "__main__":
    train_final_model()
