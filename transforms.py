import cv2
import numpy as np
from PIL import Image
import random


class RandomBackgroundTransform:
    def __init__(self):
        pass

    def _generate_random_background(self, size):
        bg = np.zeros((size, size, 3), dtype=np.uint8)
        bg_type = random.randint(0, 4)
        if bg_type == 0:
            bg[:, :, :] = random.randint(20, 235)
        elif bg_type == 1:
            bg[:, :, 0] = random.randint(20, 235)
            bg[:, :, 1] = random.randint(20, 235)
            bg[:, :, 2] = random.randint(20, 235)
        elif bg_type == 2:
            for c in range(3):
                x = np.linspace(random.randint(0, 100), random.randint(120, 255), size)
                y = np.linspace(random.randint(0, 100), random.randint(120, 255), size)
                bg[:, :, c] = (x[None, :] + y[:, None]) // 2
        elif bg_type == 3:
            bg = (np.random.rand(size, size, 3) * 180 + 30).astype(np.uint8)
        elif bg_type == 4:
            cv2.randu(bg, 30, 220)

        if random.random() < 0.5:
            bg = cv2.GaussianBlur(bg, (0, 0), random.uniform(0.5, 3.0))

        return bg

    def __call__(self, pil_image):
        img_np = np.array(pil_image.convert('RGB'))
        h, w = 64, 64

        if random.random() < 0.3:
            return pil_image

        bg = self._generate_random_background(h)

        scale = random.uniform(0.4, 0.95)
        new_h = int(h * scale)
        new_w = int(w * scale)
        hand_scaled = cv2.resize(img_np, (new_w, new_h))

        max_offset_x = w - new_w
        max_offset_y = h - new_h
        ox = random.randint(0, max_offset_x) if max_offset_x > 0 else 0
        oy = random.randint(0, max_offset_y) if max_offset_y > 0 else 0

        result = bg.copy()
        mask = (hand_scaled.sum(axis=2) > 30).astype(np.uint8) * 255
        for c in range(3):
            result[oy:oy + new_h, ox:ox + new_w, c] = np.where(
                mask > 0,
                hand_scaled[:, :, c],
                result[oy:oy + new_h, ox:ox + new_w, c]
            )

        return Image.fromarray(result)
