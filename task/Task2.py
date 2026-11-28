import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

img = np.array(Image.open("CR7.jpg").convert("L"), dtype=np.float32)

h, w = img.shape
img = img[: h - (h % 2), : w - (w % 2)]

L_rows = (img[:, 0::2] + img[:, 1::2]) / 2.0
H_rows = (img[:, 0::2] - img[:, 1::2]) / 2.0

cA = (L_rows[0::2, :] + L_rows[1::2, :]) / 2.0  # Approximation (Low)
cH = (L_rows[0::2, :] - L_rows[1::2, :]) / 2.0  # Horizontal Details
cV = (H_rows[0::2, :] + H_rows[1::2, :]) / 2.0  # Vertical Details
cD = (H_rows[0::2, :] - H_rows[1::2, :]) / 2.0  # Diagonal Details

titles = [
    "Original Image",
    "Approximation (cA)",
    "Horizontal Details (cH)",
    "Vertical Details (cV)",
    "Diagonal Details (cD)",
]
images = [img, cA, cH, cV, cD]

plt.figure(figsize=(18, 12))
for i in range(5):
  plt.subplot(2, 3, i + 1)
  plt.title(titles[i])
  plt.imshow(images[i], cmap="gray")
  plt.axis("off")

plt.tight_layout()
plt.show()