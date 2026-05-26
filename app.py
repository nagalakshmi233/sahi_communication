import streamlit as st
import cv2
import mediapipe as mp
import time

# -----------------------
# PAGE
# -----------------------
st.set_page_config(page_title="Smart Communication Assistant", layout="wide")

st.title("🤖 Smart Communication Assistant")
st.success("Real Hand Detection Started ✅")

# -----------------------
# MEDIAPIPE
# -----------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# -----------------------
# LETTER DETECTION
# -----------------------
def detect_letter(f):
    f = tuple(f)

    patterns = {
        (0,0,0,0,0): "A",      # fist
        (1,1,1,1,1): "B",      # open palm
        (1,1,1,1,0): "C",
        (0,1,0,0,0): "D",
        (1,0,0,0,0): "E",
        (1,1,0,0,0): "L",
        (1,1,1,0,0): "H",
        (0,0,0,0,1): "I",
        (0,1,1,0,0): "U",
        (0,1,1,1,0): "W",
        (0,1,0,0,1): "X",
        (1,0,0,0,1): "Y",
        (0,0,0,1,1): "Z"
    }

    return patterns.get(f, "")

# -----------------------
# FINGER DETECTION (FIXED)
# -----------------------
def fingers_up(lm, hand_label):
    fingers = []

    # Thumb logic FIX (Left vs Right)
    if hand_label == "Right":
        fingers.append(1 if lm[4].x < lm[3].x else 0)
    else:
        fingers.append(1 if lm[4].x > lm[3].x else 0)

    # Other fingers
    tips = [8,12,16,20]
    pips = [6,10,14,18]

    for tip, pip in zip(tips, pips):
        fingers.append(1 if lm[tip].y < lm[pip].y else 0)

    return fingers

# -----------------------
# UI
# -----------------------
run = st.checkbox("Start Camera")
frame_window = st.image([])
status = st.empty()

# -----------------------
# CAMERA LOOP
# -----------------------
if run:

    cap = cv2.VideoCapture(0)

    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    while run:
        success, frame = cap.read()

        if not success:
            st.error("Camera not working")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = hands.process(rgb)

        left_letter = ""
        right_letter = ""

        if result.multi_hand_landmarks and result.multi_handedness:

            for handLms, handedness in zip(
                    result.multi_hand_landmarks,
                    result.multi_handedness):

                mp_draw.draw_landmarks(
                    frame,
                    handLms,
                    mp_hands.HAND_CONNECTIONS
                )

                lm = handLms.landmark

                # 🔥 IMPORTANT FIX HERE
                label = handedness.classification[0].label
                fingers = fingers_up(lm, label)
                letter = detect_letter(fingers)

                if label == "Left":
                    left_letter = letter
                else:
                    right_letter = letter

        show_left = left_letter if left_letter else "-"
        show_right = right_letter if right_letter else "-"

        status.success(f"Detected → Left: {show_left} | Right: {show_right}")

        cv2.putText(frame, f"Left: {show_left}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0,255,0), 2)

        cv2.putText(frame, f"Right: {show_right}", (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (255,0,0), 2)

        frame_window.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        time.sleep(0.03)

    cap.release()