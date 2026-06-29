import cv2, numpy as np
from PIL import Image
import os, torch
from torchvision.transforms import ToTensor
from model import CustomNet

base = r'c:\Users\ASUS\PycharmProjects\神经网络与机器学习实训\nndl_project-master\images'


def grabcut_hand(img_rgb):
    h, w = img_rgb.shape[:2]

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)
        pad = int(max(bw, bh) * 0.3)
        rect_x = max(1, x - pad)
        rect_y = max(1, y - pad)
        rect_w = max(2, min(w - rect_x - 1, bw + pad * 2))
        rect_h = max(2, min(h - rect_y - 1, bh + pad * 2))
    else:
        margin = 5
        rect_x, rect_y = margin, margin
        rect_w, rect_h = max(2, w - 2 * margin), max(2, h - 2 * margin)

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (rect_x, rect_y, rect_w, rect_h)

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.grabCut(img_bgr, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    fg_mask = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)

    fg_contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not fg_contours:
        return img_rgb

    largest = max(fg_contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)
    pad = int(max(bw, bh) * 0.15)
    cx, cy = x + bw // 2, y + bh // 2
    size = max(bw, bh) + pad * 2
    x1 = max(0, int(cx - size / 2))
    y1 = max(0, int(cy - size / 2))
    x2 = min(w, int(cx + size / 2))
    y2 = min(h, int(cy + size / 2))
    return img_rgb[y1:y2, x1:x2]


model = torch.load('./models/model.pkl', map_location='cpu', weights_only=False)
model.eval()
img = np.array(Image.open(os.path.join(base, 'train', 'signs', 'img_0000.png')).convert('RGB'))

tests = []
tests.append(('原图64x64', img))
gray_bg = np.ones((400, 400, 3), dtype=np.uint8) * 180
gray_bg[150:214, 120:184] = img
tests.append(('灰背景', gray_bg))
black_bg = np.zeros((500, 500, 3), dtype=np.uint8)
black_bg[210:274, 210:274] = img
tests.append(('黑背景', black_bg))
cbg = cv2.resize(np.array(Image.open(os.path.join(base, 'train', 'signs_1', 'img_0050.png')).convert('RGB')), (500, 500))
cbg[200:264, 170:234] = img
tests.append(('复杂背景', cbg))

print('=' * 65)
for name, arr in tests:
    crop = grabcut_hand(arr)
    crop_64 = cv2.resize(crop, (64, 64))
    t = ToTensor()(Image.fromarray(crop_64)).unsqueeze(0)
    with torch.no_grad():
        prob = torch.softmax(model(t), 1)
        top3 = torch.topk(prob, 3)
    digits = [str(top3.indices[0][i].item()) for i in range(3)]
    probs = [f'{top3.values[0][i].item():.0%}' for i in range(3)]
    status = 'OK' if digits[0] == '5' else 'WRONG'
    print(f'{name}: crop={crop.shape[:2]} -> Top1={digits[0]}({probs[0]}) [{status}]')
print('=' * 65)
