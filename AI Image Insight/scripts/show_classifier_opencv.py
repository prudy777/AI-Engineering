# scripts/show_classifier_opencv.py
from pathlib import Path

import cv2
from src.runtime.infer_classifier import classify_path


def draw_label_on_image(bgr_image, text: str):
    """
    Draw a semi-transparent banner + label text at the top of the image.
    """
    overlay = bgr_image.copy()
    h, w = bgr_image.shape[:2]

    # Banner height
    banner_h = int(0.1 * h)
    if banner_h < 30:
        banner_h = 30

    # Draw filled rectangle (black with some transparency)
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (0, 0, 0), thickness=-1)
    alpha = 0.5
    cv2.addWeighted(overlay, alpha, bgr_image, 1 - alpha, 0, bgr_image)

    # Put label text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    margin_x = 10
    margin_y = int(banner_h * 0.7)

    cv2.putText(
        bgr_image,
        text,
        (margin_x, margin_y),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

    return bgr_image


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
        print(f"Classifying {img_path.name}...")
        result = classify_path(img_path)
        label = result["label"]
        prob = result["prob"]

        text = f"{label} ({prob:.3f})"

        # Load with OpenCV (BGR)
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"[WARN] Could not read image: {img_path}")
            continue

        bgr_annotated = draw_label_on_image(bgr, text)

        window_name = f"{img_path.name} - {text}"
        cv2.imshow(window_name, bgr_annotated)

        key = cv2.waitKey(0) & 0xFF
        cv2.destroyWindow(window_name)

        # q or Esc to quit
        if key in (ord('q'), 27):
            break

    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
