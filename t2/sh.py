import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pywt

# Read the image and convert to grayscale
image = Image.open("download.jpg").convert("L")
image_data = np.array(image, dtype=np.float64)

# 1-level 2D Discrete Wavelet Transform
wavelet_name = 'haar'
approx, (horiz, vert, diag) = pywt.dwt2(image_data, wavelet_name)

# Low Pass: keep approximation, remove details
empty = np.zeros_like(approx)
low_pass_result = pywt.idwt2((approx, (empty, empty, empty)), wavelet_name)

# High Pass: remove approximation, keep details
high_pass_result = pywt.idwt2((empty, (horiz, vert, diag)), wavelet_name)

# Show results
plt.figure(figsize=(20, 15))

plt.subplot(1, 3, 1)
plt.title("Original")
plt.imshow(image_data, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title("Wavelet Low Pass")
plt.imshow(low_pass_result, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title("Wavelet High Pass")
plt.imshow(np.abs(high_pass_result), cmap='gray')
plt.axis('off')

plt.show()