import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pywt  


image_path = 'images.jpg'  

if os.path.exists(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
else:
    image = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(image, (150, 150), 75, 180, -1)
    cv2.rectangle(image, (60, 60), (120, 120), 240, -1)

def add_salt_and_pepper_noise(img, salt_prob=0.03, pepper_prob=0.03):
    noisy_img = img.copy()
    num_salt = np.ceil(salt_prob * img.size)
    num_pepper = np.ceil(pepper_prob * img.size)
    
    coords = [np.random.randint(0, i - 1, int(num_salt)) for i in img.shape]
    noisy_img[tuple(coords)] = 255
    
    coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in img.shape]
    noisy_img[tuple(coords)] = 0
    return noisy_img

noisy_image = add_salt_and_pepper_noise(image, salt_prob=0.03, pepper_prob=0.03)
filtered_image = cv2.medianBlur(noisy_image, ksize=3)


coeffs2 = pywt.dwt2(filtered_image, 'haar')
LL, (LH, HL, HH) = coeffs2

top_row = np.hstack((LL, LH))
bottom_row = np.hstack((HL, HH))
wavelet_grid = np.vstack((top_row, bottom_row))

_, segmented_image = cv2.threshold(
    filtered_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)


plt.figure(figsize=(15, 8))


plt.subplot(2, 3, 1)
plt.imshow(image, cmap='gray')
plt.title('1. Original Image', fontweight='bold')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(noisy_image, cmap='gray')
plt.title('2. Salt & Pepper Noise', fontweight='bold')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(filtered_image, cmap='gray')
plt.title('3. Filtered (Median 3x3)', fontweight='bold')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(wavelet_grid, cmap='gray')
plt.title('4. DWT: [LL | LH]\n[HL | HH]', fontweight='bold')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(segmented_image, cmap='gray')
plt.title('5. Otsu Segmentation', fontweight='bold')
plt.axis('off')

plt.tight_layout()
plt.show()