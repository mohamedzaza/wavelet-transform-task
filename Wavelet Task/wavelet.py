import numpy as np
import matplotlib.pyplot as plt
import pywt
from PIL import Image

img = Image.open("portrait_gray_sample.png").convert("L")
img_array = np.array(img, dtype=np.float64)
LL, (LH, HL, HH) = pywt.dwt2(img_array, "haar")
low_coeffs = (
    LL,
    (
        np.zeros_like(LH),
        np.zeros_like(HL),
        np.zeros_like(HH)
    )
)
img_Low = pywt.idwt2(low_coeffs, "haar")
high_coeffs = (
    np.zeros_like(LL),
    (LH, HL, HH)
)
img_High = pywt.idwt2(high_coeffs, "haar")
rows, cols = img_array.shape
img_Low = img_Low[:rows, :cols]
img_High = img_High[:rows, :cols]
img_High = np.abs(img_High)
img_High = (img_High / (img_High.max() + 1e-10)) * 255
plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
plt.imshow(img_array, cmap="gray", vmin=0, vmax=255)
plt.title("Original Image")
plt.axis("off")
plt.subplot(1, 3, 2)
plt.imshow(img_Low, cmap="gray", vmin=0, vmax=255)
plt.title("Wavelet Low Pass Filter")
plt.axis("off")
plt.subplot(1, 3, 3)
plt.imshow(img_High, cmap="gray", vmin=0, vmax=255)
plt.title("Wavelet High Pass Filter")
plt.axis("off")
plt.tight_layout()
plt.show()
