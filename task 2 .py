
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import pywt

# 1. Load the image
base_dir = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(base_dir, "Motorcycle Detailing_ Preserving the Beauty and Performance of Your Ride - Level Up Detailing.jpg")
image = Image.open(image_path).convert("L")
img = np.array(image)

# 2. Apply Fourier Transform
fourier = np.fft.fft2(img)
fourier_shift = np.fft.fftshift(fourier)
fourier_magnitude = 20 * np.log(np.abs(fourier_shift) + 1)

# 3. Apply 2D Wavelet Transform
coeffs = pywt.dwt2(img, "haar")
LL, (LH, HL, HH) = coeffs

# 4. Display the results
plt.figure(figsize=(14, 10))

plt.subplot(2, 3, 1)
plt.imshow(img, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(fourier_magnitude, cmap="gray")
plt.title("Fourier Transform")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(LL, cmap="gray")
plt.title("Wavelet - LL (Approximation)")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(LH, cmap="gray")
plt.title("Wavelet - LH")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(HL, cmap="gray")
plt.title("Wavelet - HL")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(HH, cmap="gray")
plt.title("Wavelet - HH")
plt.axis("off")

plt.tight_layout()
output_path = os.path.join(base_dir, "output_result.png")
plt.savefig(output_path, dpi=300)
print(f"Result saved to: {output_path}")
plt.show()
