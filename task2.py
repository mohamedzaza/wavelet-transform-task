
import os
import numpy as np
import pywt
import matplotlib.pyplot as plt

folder = os.path.dirname(os.path.abspath(__file__))

img = pywt.data.camera().astype(float)

LL, (LH, HL, HH) = pywt.dwt2(img, "haar")

subbands = [
    ("LL (Approximation)", LL),
    ("LH (Horizontal Details)", np.abs(LH)),
    ("HL (Vertical Details)", np.abs(HL)),
    ("HH (Diagonal Details)", np.abs(HH)),
]

plt.figure(figsize=(10, 10))
for i, (title, band) in enumerate(subbands, start=1):
    plt.subplot(2, 2, i)
    plt.imshow(band, cmap="gray")
    plt.title(title)
    plt.axis("off")

plt.suptitle("2D Haar Wavelet Transform - Subbands", fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(folder, "haar_subbands.png"), dpi=150)
plt.show()
