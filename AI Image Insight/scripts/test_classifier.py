# scripts/test_classifier.py
from pathlib import Path

from src.runtime.infer_classifier import classify_path


def main():
    project_root = Path(__file__).resolve().parents[1]
    samples_dir = project_root / "samples"

    if not samples_dir.exists():
        print(f"[ERROR] samples/ directory not found at: {samples_dir}")
        return

    image_paths = sorted(
        p for p in samples_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not image_paths:
        print(f"[INFO] No images found in {samples_dir}. "
              f"Add some .jpg/.jpeg/.png files and run again.")
        return

    print(f"Found {len(image_paths)} sample images in {samples_dir}\n")

    for img_path in image_paths:
        result = classify_path(img_path)
        label = result["label"]
        prob = result["prob"]
        print(f"{img_path.name:<30} ->  pred={label:<10} (p={prob:.3f})")

    print("\nDone.")


if __name__ == "__main__":
    main()
