# -*- coding: utf-8 -*- #

# -----------------------------------------------------------------------
# File Name:    camera.py
# Version:      ver3_0
# Created:      2026/06/29
# Description:  摄像头实时手势识别，窗口即ROI区域，手放画面中自动识别
# -----------------------------------------------------------------------

import cv2
import torch
from torchvision.transforms import ToTensor
from PIL import Image
from model import CustomNet
import time


def main():
    model = torch.load('./models/model.pkl', map_location='cpu', weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头！")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("=" * 50)
    print("  手势数字实时识别（ROI自动模式）")
    print("  将手势放入窗口画面中即可")
    print("  Q/ESC - 退出")
    print("=" * 50)

    roi_size = 300
    roi_x1 = 320 - roi_size // 2
    roi_y1 = 240 - roi_size // 2
    roi_x2 = roi_x1 + roi_size
    roi_y2 = roi_y1 + roi_size

    last_time = time.time()
    last_result = "识别中..."
    interval = 0.3

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]

        now = time.time()
        if now - last_time >= interval:
            last_time = now
            frame_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            pil_img = pil_img.convert('RGB').resize((64, 64), Image.LANCZOS)
            tensor = ToTensor()(pil_img).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(tensor)
                probabilities = torch.softmax(output, dim=1)
                top3_prob, top3_idx = torch.topk(probabilities, 3)

            result_parts = []
            for i in range(3):
                digit = top3_idx[0][i].item()
                prob = top3_prob[0][i].item()
                result_parts.append(f"{digit}:{prob:.0%}")
            last_result = " | ".join(result_parts)

        display = roi.copy()
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (roi_size, 60), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.4, display, 0.6, 0, display)
        cv2.putText(display, last_result, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, "Q 退出", (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        cv2.imshow("手势识别", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
