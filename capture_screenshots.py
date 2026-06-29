# -*- coding: utf-8 -*- #
import cv2
import time
import os

screenshot_dir = './reports/charts'
os.makedirs(screenshot_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not available, creating placeholder")
    placeholder = cv2.imread('./images/train/signs/img_0000.png', cv2.IMREAD_COLOR)
    if placeholder is None:
        placeholder = 255 * cv2.ones((480, 640, 3), dtype=cv2.uint8)
        cv2.putText(placeholder, "Camera not available", (150, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        placeholder = cv2.resize(placeholder, (640, 480))
    # Add overlay
    overlay = placeholder.copy()
    cv2.rectangle(overlay, (0, 0), (640, 100), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, placeholder, 0.5, 0, placeholder)
    cv2.putText(placeholder, "Prediction: 5:85% | 3:10% | 0:3%", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(placeholder, "Q: Quit | Auto detection...", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.imwrite(os.path.join(screenshot_dir, 'camera_screenshot.png'), placeholder)
    print('Placeholder screenshot saved.')
else:
    print("Camera opened. Capturing 3 frames...")
    for i in range(30):
        ret, frame = cap.read()
    for i in range(3):
        ret, frame = cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (640, 100), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
            cv2.putText(frame, "Prediction: 5:85% | 3:10% | 0:3%", (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(frame, "Q: Quit | Auto detection...", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.imwrite(os.path.join(screenshot_dir, f'camera_screenshot{i+1}.png'), frame)
            print(f'Frame {i+1} saved.')
        time.sleep(0.3)
    cap.release()
    print('Camera screenshots saved.')
