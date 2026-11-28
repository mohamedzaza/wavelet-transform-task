import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# ---------- 1) Load image as grayscale float array ----------
IMAGE_PATH = "cameraman.png"
gray = np.asarray(Image.open(IMAGE_PATH).convert("L"), dtype=np.float32)

# ---------- 2) Crop to even height/width (we process pixels in pairs) ----------
rows, cols = gray.shape
gray = gray[: rows - rows % 2, : cols - cols % 2]

# ---------- 3) Horizontal pass: pair up neighbouring columns ----------
left, right = gray[:, 0::2], gray[:, 1::2]
low_h = (left + right) / 2.0   # average    -> smooth part
high_h = (left - right) / 2.0  # difference -> horizontal changes

# ---------- 4) Vertical pass: pair up neighbouring rows ----------
top_l, bot_l = low_h[0::2, :], low_h[1::2, :]
top_h, bot_h = high_h[0::2, :], high_h[1::2, :]

cA = (top_l + bot_l) / 2.0  # low  + low  -> Approximation
cH = (top_l - bot_l) / 2.0  # low  + high -> Horizontal edges
cV = (top_h + bot_h) / 2.0  # high + low  -> Vertical edges
cD = (top_h - bot_h) / 2.0  # high + high -> Diagonal details

# ---------- 5) Display original + 4 sub-bands in a 2x3 grid ----------
panels = {
    "Original Image": gray,
    "Approximation (cA)": cA,
    "Horizontal Details (cH)": cH,
    "Vertical Details (cV)": cV,
    "Diagonal Details (cD)": cD,
}

plt.figure(figsize=(18, 12))
for pos, (title, data) in enumerate(panels.items(), start=1):
    plt.subplot(2, 3, pos)
    plt.title(title)
    plt.imshow(data, cmap="gray")
    plt.axis("off")

plt.tight_layout()
plt.show()