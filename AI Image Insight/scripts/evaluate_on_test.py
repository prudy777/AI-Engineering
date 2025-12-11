# scripts/evaluate_on_test.py
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.runtime.infer_classifier import classify_path


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    test_dir = project_root / "data" / "test"

    if not test_dir.exists():
        raise SystemExit(f"Test folder not found: {test_dir}")

    # assume subfolders are class names: cats/, dogs/, etc.
    class_dirs = [d for d in test_dir.iterdir() if d.is_dir()]
    if not class_dirs:
        raise SystemExit(f"No class folders found in {test_dir}")

    total = 0
    correct = 0

    for class_dir in class_dirs:
        true_label = class_dir.name
        image_paths = [
            p for p in class_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        print(f"\n=== Class '{true_label}' ({len(image_paths)} images) ===")

        for img_path in image_paths:
            total += 1
            result = classify_path(img_path)
            pred_label = result["label"]
            is_correct = (pred_label == true_label)
            correct += int(is_correct)

            print(
                f"{img_path.name:30s}  ->  pred={pred_label:10s} "
                f"(p={result['prob']:.3f})  {'✅' if is_correct else '❌'}"
            )

    if total > 0:
        acc = correct / total
        print(f"\nOverall test accuracy: {correct}/{total} = {acc:.3f}")
    else:
        print("No test images found.")


if __name__ == "__main__":
    main()
