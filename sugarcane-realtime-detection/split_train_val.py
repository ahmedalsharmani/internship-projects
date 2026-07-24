import random
import shutil
from pathlib import Path

VAL_RATIO = 0.15
SEED = 42

TRAIN_DIR = Path("data/train")
VAL_DIR = Path("data/val")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXTS

def main():
    random.seed(SEED)

    if not TRAIN_DIR.exists():
        print(f"❌ Missing folder: {TRAIN_DIR}")
        return

    classes = [d for d in TRAIN_DIR.iterdir() if d.is_dir()]
    if not classes:
        print(f"❌ No class folders found inside: {TRAIN_DIR}")
        return

    VAL_DIR.mkdir(parents=True, exist_ok=True)

    print("Creating validation split by COPYING from train → val")
    print(f"VAL_RATIO = {VAL_RATIO}  (about {VAL_RATIO*100:.0f}%)")
    print("-" * 60)

    total = 0

    for cls_dir in sorted(classes, key=lambda x: x.name.lower()):
        cls_name = cls_dir.name
        images = [p for p in cls_dir.rglob("*") if p.is_file() and is_image(p)]
        if not images:
            print(f"⚠️ {cls_name}: no images found")
            continue

        random.shuffle(images)

        n_val = int(len(images) * VAL_RATIO)
        n_val = max(n_val, 1)  # at least 1

        dst_cls = VAL_DIR / cls_name
        dst_cls.mkdir(parents=True, exist_ok=True)

        copied = 0
        for p in images[:n_val]:
            dst = dst_cls / p.name
            if dst.exists():
                continue
            shutil.copy2(p, dst)
            copied += 1

        total += copied
        print(f"✅ {cls_name:<10} train={len(images):<4}  val_copied={copied}")

    print("-" * 60)
    print(f"Done. Total copied to val: {total}")
    print(f"Val folder: {VAL_DIR.resolve()}")

if __name__ == "__main__":
    main()
