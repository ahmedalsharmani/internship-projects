import os

base = "data/PlantDoc"

for s in ["train", "valid", "test"]:
    p = os.path.join(base, s)
    if os.path.exists(p):
        print(
            s,
            "images:", len(os.listdir(os.path.join(p, "images"))),
            "labels:", len(os.listdir(os.path.join(p, "labels")))
        )
