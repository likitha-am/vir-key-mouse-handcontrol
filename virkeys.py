import cv2
import mediapipe as mp
import time

screen_width, screen_height = 1280, 720
tap_speed_threshold = 0.02  # movement speed for tap detection

# Keyboard layout
keys = [
    ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"],
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L"],
    ["Z", "X", "C", "V", "B", "N", "M", "SPACE", "BACK"]
]
key_w, key_h = 70, 70

# Mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

# Variables
typed_text = ""
prev_y = None
tap_time = 0
last_key = None

def draw_keyboard(img, hover=None):
    """Draws keyboard on webcam feed"""
    key_positions = []
    for row_idx, row in enumerate(keys):
        for col_idx, key in enumerate(row):
            x = col_idx * (key_w + 5) + 50
            y = row_idx * (key_h + 5) + 150
            color = (255, 0, 255)  # default pink
            if hover == key:
                color = (255, 150, 0)  # hover orange
            cv2.rectangle(img, (x, y), (x + key_w, y + key_h), color, -1)
            text_display = " " if key == "SPACE" else key
            cv2.putText(img, text_display, (x + 15, y + 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            key_positions.append((key, (x, y, key_w, key_h)))
    return key_positions

def key_under_finger(fx, fy, key_positions):
    for key, (x, y, w, h) in key_positions:
        if x <= fx <= x + w and y <= fy <= y + h:
            return key
    return None

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    # Draw typed text area
    cv2.rectangle(frame, (50, 50), (1180, 120), (50, 50, 50), -1)
    cv2.putText(frame, typed_text, (60, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

    # Draw keyboard
    key_positions = draw_keyboard(frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            lm = hand_landmarks.landmark
            index_tip = lm[8]

            fx = int(index_tip.x * frame.shape[1])
            fy = int(index_tip.y * frame.shape[0])

            # Detect hover
            hovered_key = key_under_finger(fx, fy, key_positions)

            # Tap detection based on finger speed
            if prev_y is not None:
                speed = abs(index_tip.y - prev_y)
                if speed > tap_speed_threshold and time.time() - tap_time > 0.5:
                    if hovered_key:
                        if hovered_key == "SPACE":
                            typed_text += " "
                        elif hovered_key == "BACK":
                            typed_text = typed_text[:-1]
                        else:
                            typed_text += hovered_key
                        tap_time = time.time()
                        last_key = hovered_key
            prev_y = index_tip.y

            # Highlight hover key
            if hovered_key:
                key_positions = draw_keyboard(frame, hover=hovered_key)

    cv2.imshow("Air Tap Virtual Keyboard", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
