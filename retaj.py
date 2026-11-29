import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pywt

img = Image.open('images (4).jpeg').convert('L')
img_arr = np.array(img)

coeffs = pywt.dwt2(img_arr, 'haar')
LL,(HL,LH,HH) = coeffs

mask_low= pywt.idwt2((LL,(None,None,None)),'haar')
mask_high = pywt.idwt2((None,(HL,LH,HH)),'haar')

plt.figure(figsize=(20,15))

plt.subplot(1,3,1)
plt.title('original')
plt.imshow(img_arr,cmap='gray')
plt.axis('off')

plt.subplot(1,3,2)
plt.title('low pass')
plt.imshow(mask_low,cmap='gray')
plt.axis('off')

plt.subplot(1,3,3)
plt.title('high pass')
plt.imshow(mask_high,cmap='gray')
plt.axis('off')

plt.show()