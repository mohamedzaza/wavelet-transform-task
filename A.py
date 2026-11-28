
import cv2
import matplotlib.pyplot as plt
import pywt

# Read image
img = cv2.imread('plant.jpg', 0)

if img is None:
    print("Image not found")
else:
    # Apply wavelet transform
    LL, (LH, HL, HH) = pywt.dwt2(img, 'haar')

    # Show original image
    plt.figure(figsize=(10, 7))

    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')

    # Show LL
    plt.subplot(2, 3, 2)
    plt.imshow(LL, cmap='gray')
    plt.title('LL')
    plt.axis('off')

    # Show LH
    plt.subplot(2, 3, 3)
    plt.imshow(LH, cmap='gray')
    plt.title('LH')
    plt.axis('off')

    # Show HL
    plt.subplot(2, 3, 4)
    plt.imshow(HL, cmap='gray')
    plt.title('HL')
    plt.axis('off')

    # Show HH
    plt.subplot(2, 3, 5)
    plt.imshow(HH, cmap='gray')
    plt.title('HH')
    plt.axis('off')

    plt.tight_layout()
    plt.show()
