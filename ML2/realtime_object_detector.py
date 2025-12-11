import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions,
)

def main():
    # 1. Load the pretrained model (ImageNet classes)
    print("Loading model... (one-time)")
    model = MobileNetV2(weights="imagenet")
    input_size = (224, 224)

    # 2. Start the webcam (0 = default camera)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Press 'q' to quit the app.")

    while True:
        # 3. Read a frame from the camera
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame.")
            break

        # 4. Prepare frame for the model
        #    - Resize to 224x224
        #    - Convert BGR (OpenCV) to RGB (Keras)
        #    - Add batch dimension
        frame_resized = cv2.resize(frame, input_size)
        rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        x = np.expand_dims(rgb, axis=0)
        x = preprocess_input(x)

        # 5. Predict with the model
        preds = model.predict(x, verbose=0)
        decoded = decode_predictions(preds, top=1)[0][0]
        class_name = decoded[1]       # e.g. 'water_bottle'
        confidence = decoded[2]       # e.g. 0.87

        label = f"{class_name} ({confidence*100:.1f}%)"

        # 6. Draw label on the original frame
        # Put a background rectangle for readability
        cv2.rectangle(frame, (10, 10), (550, 60), (0, 0, 0), -1)
        cv2.putText(
            frame,
            label,
            (15, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # 7. Show the frame
        cv2.imshow("Real-time Object Detector (press 'q' to quit)", frame)

        # 8. Exit when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # 9. Release resources
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
