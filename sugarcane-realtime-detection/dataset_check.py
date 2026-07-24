from pathlib import Path
from collections import defaultdict

DATA_DIR = Path("data")
SPLITS = ["train", "val", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def count_images(folder: Path):
    """
    Returns:
      class_counts: dict[class_name] -> count
      total: int
    """
    class_counts = {}
    total = 0

    if not folder.exists():
        return class_counts, total

    # class folders = immediate subfolders
    class_dirs = [d for d in folder.iterdir() if d.is_dir()]
    for cls_dir in sorted(class_dirs, key=lambda x: x.name.lower()):
        files = [p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
        class_counts[cls_dir.name] = len(files)
        total += len(files)

    return class_counts, total

def main():
    print("📦 Dataset check")
    print("=" * 60)

    # collect all classes seen across splits
    all_classes = set()
    split_counts = {}

    for split in SPLITS:
        split_path = DATA_DIR / split
        class_counts, total = count_images(split_path)
        split_counts[split] = (class_counts, total)
        all_classes.update(class_counts.keys())

    all_classes = sorted(all_classes, key=str.lower)

    # Print per split
    for split in SPLITS:
        class_counts, total = split_counts[split]
        print(f"\n✅ Split: {split}  ({DATA_DIR / split})")
        if not (DATA_DIR / split).exists():
            print("   ❌ folder not found")
            continue
        if not class_counts:
            print("   ⚠️  no class folders / no images found")
            continue

        for cls in all_classes:
            if cls in class_counts:
                print(f"   - {cls:<12} : {class_counts[cls]}")
            else:
                print(f"   - {cls:<12} : 0  (missing folder)")

        print(f"   TOTAL images: {total}")

    # quick warnings
    print("\n" + "=" * 60)
    # Check class consistency across splits
    for split in SPLITS:
        class_counts, _ = split_counts[split]
        missing = [c for c in all_classes if c not in class_counts]
        if (DATA_DIR / split).exists() and missing:
            print(f"⚠️  {split} is missing class folders: {missing}")

    # Check if val exists
    if not (DATA_DIR / "val").exists():
        print("⚠️  val split does not exist yet. We'll create it next (split from train).")

    print("✅ Done.")

if __name__ == "__main__":
    main()
