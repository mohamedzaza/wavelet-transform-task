import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pywt

img = Image.open("images.jpg").convert("L")
img_array = np.array(img, dtype=np.float64)

wavelet = 'haar'
cA, (cH, cV, cD) = pywt.dwt2(img_array, wavelet)

zeros = np.zeros_like(cA)
img_Low = pywt.idwt2((cA, (zeros, zeros, zeros)), wavelet)
img_High = pywt.idwt2((zeros, (cH, cV, cD)), wavelet)

plt.figure(figsize=(20, 15))
plt.subplot(1, 3, 1)
plt.title("Original")
plt.imshow(img_array, cmap='gray')
plt.axis('off')
plt.subplot(1, 3, 2)
plt.title("Wavelet Low Pass")
plt.imshow(img_Low, cmap='gray')
plt.axis('off')
plt.subplot(1, 3, 3)
plt.title("Wavelet High Pass")
plt.imshow(np.abs(img_High), cmap='gray')
plt.axis('off')
plt.show()