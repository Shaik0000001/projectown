import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import pyttsx3
from collections import deque, Counter

# ==========================
# Load Model
# ==========================
model = tf.keras.models.load_model("models/sign_language_model.keras")

# Labels
labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# ==========================
# Text To Speech
# ==========================
engine = pyttsx3.init()
engine.setProperty("rate", 150)

# ==========================
# Variables
# ==========================
history = deque(maxlen=10)

current_text = ""

last_letter = ""

last_spoken = ""

# ==========================
# MediaPipe
# ==========================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ==========================
# Webcam
# ==========================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not found")
    exit()

# ==========================
# Main Loop
# ==========================
while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    predicted_letter = "..."
    confidence = 0.0

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw Hand
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Prepare Image
            img = cv2.resize(frame, (224, 224))
            img = img.astype(np.float32) / 255.0
            img = np.expand_dims(img, axis=0)

            # Predict
            prediction = model.predict(img, verbose=0)

            confidence = float(np.max(prediction))

            index = np.argmax(prediction)

            if confidence > 0.80:

                history.append(labels[index])

                predicted_letter = Counter(history).most_common(1)[0][0]

                last_letter = predicted_letter

    # ==========================
    # Display
    # ==========================

    cv2.putText(
        frame,
        f"Prediction : {predicted_letter}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence : {confidence*100:.1f}%",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,0,0),
        2
    )

    cv2.putText(
        frame,
        f"Current Text : {current_text}",
        (20,120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,255,255),
        2
    )

    cv2.putText(
        frame,
        "A:Add  S:Speak  C:Clear  Backspace:Delete  Q:Quit",
        (20,460),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255,255,255),
        2
    )

    cv2.imshow("Real-Time ISL Translator", frame)

    # ==========================
    # Keyboard Controls
    # ==========================
       # ==========================
    # Keyboard Controls
    # ==========================
    key = cv2.waitKey(1) & 0xFF

    # A = Add Letter
    if key == ord('a') or key == ord('A'):
        if last_letter != "":
            current_text += last_letter
            print("Current Text:", current_text)

    # S = Speak
    elif key == ord('s') or key == ord('S'):
        print("Speaking:", current_text)
        if current_text.strip():
            engine.stop()
            engine.say(current_text)
            engine.runAndWait()

    # Space
    elif key == 32:
        current_text += " "

    # Backspace
    elif key == 8:
        current_text = current_text[:-1]

    # C = Clear
    elif key == ord('c') or key == ord('C'):
        current_text = ""
        last_letter = ""
        print("Text Cleared")

    # ESC or Q = Exit
    elif key == 27 or key == ord('q') or key == ord('Q'):
        break


# ==========================
# Cleanup
# ==========================
cap.release()
cv2.destroyAllWindows()