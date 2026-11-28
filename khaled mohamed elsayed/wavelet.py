import numpy as np
import matplotlib.pyplot as plt
import pywt
from PIL import Image

# Read the image and convert to grayscale
img = Image.open("sport car.jpg").convert("L")

# Convert PIL Image to NumPy array
img_array = np.array(img)

# Apply 2D Wavelet Transform
wavelet = 'haar'
coeffs = pywt.dwt2(img_array, wavelet)

# Extract coefficients
cA, (cH, cV, cD) = coeffs

# Reconstruct Approximation (Low Frequency)
img_Low = pywt.idwt2((cA, (None, None, None)), wavelet)

# Reconstruct Horizontal Details
img_Horizontal = pywt.idwt2(
    (np.zeros_like(cA), (cH, None, None)), wavelet
)

# Reconstruct Vertical Details
img_Vertical = pywt.idwt2(
    (np.zeros_like(cA), (None, cV, None)), wavelet
)

# Reconstruct Diagonal Details
img_Diagonal = pywt.idwt2(
    (np.zeros_like(cA), (None, None, cD)), wavelet
)

# Show results
plt.figure(figsize=(18, 12))

plt.subplot(2, 3, 1)
plt.title("Original Image")
plt.imshow(img_array, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.title("Approximation (Low Frequency)")
plt.imshow(img_Low, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.title("Horizontal Details")
plt.imshow(img_Horizontal, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.title("Vertical Details")
plt.imshow(img_Vertical, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.title("Diagonal Details")
plt.imshow(img_Diagonal, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()