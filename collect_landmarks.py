import cv2
import mediapipe as mp
import csv
import os
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

DATA_DIR = "landmark_data"
os.makedirs(DATA_DIR, exist_ok=True)

letters = [chr(i) for i in range(65, 91)]  # A-Z
samples_per_letter = 150  # you can increase for better accuracy

cap = cv2.VideoCapture(0)

for letter in letters:
    print(f"\n➡️ Show sign for: {letter}")
    time.sleep(3)
    data_file = os.path.join(DATA_DIR, f"{letter}.csv")

    with open(data_file, mode="w", newline="") as f:
        writer = csv.writer(f)
        for i in range(samples_per_letter):
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            if result.multi_hand_landmarks:
                for handLms in result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
                    landmarks = []
                    for lm in handLms.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])
                    writer.writerow(landmarks)

            cv2.putText(frame, f"{letter} - {i}/{samples_per_letter}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Collecting Landmarks", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

cap.release()
cv2.destroyAllWindows()
hands.close()
