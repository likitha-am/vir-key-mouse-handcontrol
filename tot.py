import cv2
import mediapipe as mp
import pyautogui
import math
import time
import subprocess
import os

# Hand tracking setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Screen size
screen_width, screen_height = pyautogui.size()

# Variables
mode = "mouse"
keyboard_open = False
click_delay = 0.3
last_click_time = 0
sensitivity_factor = 3.5  # Wrist movement multiplier
pinch_threshold = 55  # Distance in pixels for click gestures
scroll_threshold = 90
scroll_speed = 20

# On-screen keyboard functions
def open_keyboard():
    try:
        subprocess.Popen(r"C:\Windows\System32\TabTip.exe")
    except Exception as e:
        print("Error opening keyboard:", e)

def close_keyboard():
    try:
        os.system("taskkill /IM TabTip.exe /F")
    except Exception as e:
        print("Error closing keyboard:", e)

# Distance calculator
def distance(point1, point2):
    return math.hypot(point2[0] - point1[0], point2[1] - point1[1])

# Start video capture
cap = cv2.VideoCapture(0)

# Wrist center reference
base_wrist_x, base_wrist_y = None, None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract points
            landmarks = hand_landmarks.landmark
            h, w, _ = frame.shape
            coords = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

            wrist = coords[0]
            index_tip = coords[8]
            middle_tip = coords[12]
            thumb_tip = coords[4]
            pinky_tip = coords[20]

            # Always compute distances (so mode switching logic can use them)
            thumb_index_dist = distance(thumb_tip, index_tip)
            index_middle_dist = distance(index_tip, middle_tip)
            thumb_pinky_dist = distance(thumb_tip, pinky_tip)

            # Initialize wrist base position
            if base_wrist_x is None:
                base_wrist_x, base_wrist_y = wrist

            # Calculate movement relative to wrist base
            move_x = (wrist[0] - base_wrist_x) * sensitivity_factor
            move_y = (wrist[1] - base_wrist_y) * sensitivity_factor

            if mode == "mouse":
                # Move mouse by relative motion
                # Negate X move so hand right -> cursor right (adjust if needed)
                try:
                    pyautogui.moveRel(-move_x, move_y, duration=0.01)
                except Exception:
                    # sometimes moveRel can throw if values are NaN — ignore
                    pass

                # Gestures
                current_time = time.time()

                # Left click
                if thumb_index_dist < pinch_threshold and (current_time - last_click_time) > click_delay:
                    pyautogui.click()
                    last_click_time = current_time

                # Right click
                elif index_middle_dist < pinch_threshold and (current_time - last_click_time) > click_delay:
                    pyautogui.rightClick()
                    last_click_time = current_time

                # Scroll up/down (thumb + index pinch but far from middle)
                elif thumb_index_dist < scroll_threshold and index_middle_dist > scroll_threshold:
                    if move_y < -5:  # Scroll up
                        pyautogui.scroll(scroll_speed)
                    elif move_y > 5:  # Scroll down
                        pyautogui.scroll(-scroll_speed)

            # Mode switch gesture — pinch thumb + index + middle together OR thumb+pinky (you used thumb+pinky earlier)
            # We keep using the triple-pinch (thumb+index and index+middle) as before, but also allow thumb-pinky
            current_time = time.time()
            # require a small cooldown between mode switches
            MODE_SWITCH_COOLDOWN = 1.0

            # check if enough time passed since last click/switch
            if (current_time - last_click_time) > MODE_SWITCH_COOLDOWN:
                if (thumb_index_dist < pinch_threshold and index_middle_dist < pinch_threshold) or (thumb_pinky_dist < pinch_threshold):
                    # toggle mode
                    if mode == "mouse":
                        mode = "keyboard"
                        open_keyboard()
                        keyboard_open = True
                        print("Switched to Keyboard mode")
                        # reset base wrist so when returning to mouse mode it doesn't jump
                        base_wrist_x, base_wrist_y = None, None
                        last_click_time = current_time
                        time.sleep(0.3)
                    else:
                        mode = "mouse"
                        close_keyboard()
                        keyboard_open = False
                        print("Switched to Mouse mode")
                        base_wrist_x, base_wrist_y = None, None
                        last_click_time = current_time
                        time.sleep(0.3)

            # Optional: draw helpful info on frame
            cv2.putText(frame, f"Mode:{mode}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
            cv2.putText(frame, f"Pinch(I-T):{int(thumb_index_dist)} P-M:{int(index_middle_dist)}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

    else:
        # no hand detected — you might want to re-center base wrist on next detection
        pass

    cv2.imshow("Hand Control", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()