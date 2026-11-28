
import cv2
import pywt
import matplotlib.pyplot as plt
import os

# Create output folder
os.makedirs("images", exist_ok=True)

# Read original image
image = cv2.imread("image.jpg", cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError("Please add input.jpg inside images folder")

# Apply 2D Discrete Wavelet Transform
wavelet = "haar"
coeffs = pywt.dwt2(image, wavelet)

# Extract coefficients
LL, (LH, HL, HH) = coeffs

# Reconstruct image
reconstructed = pywt.idwt2(coeffs, wavelet)

# Display results
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(LL, cmap="gray")
plt.title("Approximation (LL)")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(LH, cmap="gray")
plt.title("Horizontal Details (LH)")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(HL, cmap="gray")
plt.title("Vertical Details (HL)")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(HH, cmap="gray")
plt.title("Diagonal Details (HH)")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(reconstructed, cmap="gray")
plt.title("Reconstructed Image")
plt.axis("off")

plt.tight_layout()

# Save results
plt.savefig("images/wavelet_results.png", dpi=300)

plt.show()

print("Wavelet Transform completed successfully!")
print("Original Image Shape:", image.shape)
print("Approximation Shape:", LL.shape)
print("Reconstructed Image Shape:", reconstructed.shape)
