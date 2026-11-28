import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

image = Image.open("download.avif").convert("L")
pixels = np.array(image, dtype=float)
h, w = pixels.shape
if w % 2 != 0:
    pixels = pixels[:, :-1]
    w -= 1
low_h = np.zeros((h, w // 2))
high_h = np.zeros((h, w // 2))

for r in range(h):
    for c in range(0, w, 2):
        p1 = pixels[r, c]
        p2 = pixels[r, c + 1]

        low_h[r, c // 2] = (p1 + p2) / 2
        high_h[r, c // 2] = (p1 - p2) / 2

h2, w2 = low_h.shape
if h2 % 2 != 0:
    low_h = low_h[:-1, :]
    high_h = high_h[:-1, :]
    h2 -= 1

LL = np.zeros((h2 // 2, w2))
LH = np.zeros((h2 // 2, w2))
HL = np.zeros((h2 // 2, w2))
HH = np.zeros((h2 // 2, w2))

for c in range(w2):
    for r in range(0, h2, 2):
        a = low_h[r, c]
        b = low_h[r + 1, c]
        LL[r // 2, c] = (a + b) / 2
        LH[r // 2, c] = (a - b) / 2

        a = high_h[r, c]
        b = high_h[r + 1, c]
        HL[r // 2, c] = (a + b) / 2
        HH[r // 2, c] = (a - b) / 2

panels = [
    ("Original", pixels),
    ("LL - Approximation", LL),
    ("LH - Horizontal Details", LH),
    ("HL - Vertical Details", HL),
    ("HH - Diagonal Details", HH),
]

plt.figure(figsize=(12, 8))

for idx, (name, data) in enumerate(panels, start=1):
    plt.subplot(2, 3, idx)
    plt.title(name)
    plt.imshow(data, cmap="gray")
    plt.axis("off")

plt.tight_layout()
plt.show()