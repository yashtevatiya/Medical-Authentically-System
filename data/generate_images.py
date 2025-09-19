# Save a few dummy images for YOLO authentication
import cv2
import numpy as np
import os

os.makedirs('data/images', exist_ok=True)

for i, name in enumerate(['Alice', 'Bob', 'Charlie']):
    img = np.ones((100, 100, 3), dtype=np.uint8) * (50 + i*50)
    cv2.putText(img, name, (5, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    cv2.imwrite(f'data/images/{name}.jpg', img)
print('Dummy images saved.')
