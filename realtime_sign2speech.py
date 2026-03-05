import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
from collections import deque, Counter
from flask import Flask, render_template, request, jsonify
import pyttsx3
import urllib.parse
import requests

# ===============================
# Load trained RandomForest model
# ===============================
with open("landmark_model.pkl", "rb") as f:
    model = pickle.load(f)

# ===============================
# Flask app setup
# ===============================
app = Flask(__name__)

# ===============================
# Mediapipe setup
# ===============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# ===============================
# Speech Engine
# ===============================
engine = pyttsx3.init()
engine.setProperty("rate", 150)

# ===============================
# Realtime recognition variables
# ===============================
recent_preds = deque(maxlen=8)
last_letter = ""
word = ""
last_spoken_letter = time.time()
last_spoken_word = time.time()
COOLDOWN_LETTER = 1.0      # speak letter every 1 sec
WORD_PAUSE_SEC = 2.0        # speak word after 2 sec pause
no_hand_start = None

# ===============================
# ESP8266 LCD config
# ===============================
ESP_IP = "192.168.43.97"  # replace with your ESP8266 IP
ESP_ENDPOINT = f"http://{ESP_IP}/display?word="

# ===============================
# Helper functions
# ===============================
def speak(text):
    """Speak in a separate thread"""
    def run():
        engine.say(text)
        engine.runAndWait()
    import threading
    threading.Thread(target=run).start()

def update_lcd(word_text):
    """Send word to ESP8266 LCD"""
    try:
        encoded_word = urllib.parse.quote(word_text)
        url = ESP_ENDPOINT + encoded_word
        print(f"Sending to LCD: {url}")
        requests.get(url, timeout=0.5)
    except Exception as e:
        print("LCD Error:", e)

# ===============================
# Flask Routes
# ===============================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/detect", methods=["POST"])
def detect():
    global last_letter, word, last_spoken_letter, last_spoken_word, no_hand_start

    file = request.files["frame"]
    npimg = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    detected_letter = ""
    hands_detected = False

    if result.multi_hand_landmarks:
        hands_detected = True
        no_hand_start = None

        for handLms in result.multi_hand_landmarks:
            landmarks = []
            for lm in handLms.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            pred = model.predict([landmarks])[0]
            recent_preds.append(pred)

            # stabilize prediction
            stable_pred = Counter(recent_preds).most_common(1)[0][0]

            # speak letter
            if (time.time() - last_spoken_letter) > COOLDOWN_LETTER and stable_pred != last_letter:
                last_letter = stable_pred
                word += stable_pred
                detected_letter = stable_pred
                print(f"Detected Letter: {stable_pred}")

                speak(stable_pred)
                update_lcd(word)
                last_spoken_letter = time.time()

    else:
        # No hand detected — check for word completion
        if no_hand_start is None:
            no_hand_start = time.time()
        elif (time.time() - no_hand_start) > WORD_PAUSE_SEC and word:
            if (time.time() - last_spoken_word) > WORD_PAUSE_SEC:
                print(f"🟢 Word completed: {word}")
                speak(word)
                update_lcd(word)
                last_spoken_word = time.time()

            word = ""
            last_letter = ""
            no_hand_start = None

    return jsonify({
        "hands_detected": hands_detected,
        "detected_letter": detected_letter,
        "current_word": word
    })

@app.route("/get_word", methods=["GET"])
def get_word():
    global word
    return word if word else " "

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
