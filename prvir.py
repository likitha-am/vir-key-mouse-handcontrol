import cv2
import mediapipe as mp
import pyautogui
import time
import numpy as np

# Screen size
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

# Movement scaling factor — smaller = slower cursor
MOVEMENT_SCALE = 1.5

# Mediapipe setup
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Smooth movement vars
prev_x, prev_y = 0, 0
smooth_factor = 5

# Click debounce
last_click_time = 0
click_delay = 0.25  # seconds

# Hand detection
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, image = cap.read()
    if not success:
        continue

    image = cv2.flip(image, 1)  # Mirror effect
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_image)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Landmarks
            index_finger = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            middle_finger = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]

            # Cursor movement
            x, y = index_finger.x, index_finger.y
            screen_x = int((x - 0.5) * MOVEMENT_SCALE * SCREEN_WIDTH + SCREEN_WIDTH // 2)
            screen_y = int((y - 0.5) * MOVEMENT_SCALE * SCREEN_HEIGHT + SCREEN_HEIGHT // 2)

            curr_x = prev_x + (screen_x - prev_x) / smooth_factor
            curr_y = prev_y + (screen_y - prev_y) / smooth_factor

            pyautogui.moveTo(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y

            # Distances (normalized coords, multiplied by image size for stability)
            thumb_index_dist = np.hypot(
                (thumb_tip.x - index_finger.x) * 640,
                (thumb_tip.y - index_finger.y) * 480
            )
            index_middle_dist = np.hypot(
                (middle_finger.x - index_finger.x) * 640,
                (middle_finger.y - index_finger.y) * 480
            )

            current_time = time.time()

            # Left click
            if thumb_index_dist < 55 and (current_time - last_click_time) > click_delay:
                pyautogui.click()
                last_click_time = current_time

            # Right click
            elif index_middle_dist < 55 and (current_time - last_click_time) > click_delay:
                pyautogui.rightClick()
                last_click_time = current_time

            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow('Virtual Mouse', image)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
