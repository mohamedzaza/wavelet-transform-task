import numpy as np
import matplotlib.pyplot as plt
import pywt
from PIL import Image

# Load the image and convert it to grayscale
source_image = Image.open("photo_2024-05-12_02-36-54.jpg").convert("L")

# Convert the grayscale image into a NumPy array
gray_matrix = np.array(source_image)

# Define the wavelet type and apply 2D Discrete Wavelet Transform (DWT)
wavelet_name = 'haar'
wavelet_coeffs = pywt.dwt2(gray_matrix, wavelet_name)

# Unpack approximation and detail coefficients
approx_coeff, (horiz_coeff, vert_coeff, diag_coeff) = wavelet_coeffs

# Reconstruct the low-frequency approximation image
low_freq_img = pywt.idwt2((approx_coeff, (None, None, None)), wavelet_name)

# Reconstruct the horizontal details image
horiz_details_img = pywt.idwt2(
    (np.zeros_like(approx_coeff), (horiz_coeff, None, None)), wavelet_name
)

# Reconstruct the vertical details image
vert_details_img = pywt.idwt2(
    (np.zeros_like(approx_coeff), (None, vert_coeff, None)), wavelet_name
)

# Reconstruct the diagonal details image
diag_details_img = pywt.idwt2(
    (np.zeros_like(approx_coeff), (None, None, diag_coeff)), wavelet_name
)

# Initialize the figure size for plotting
plt.figure(figsize=(18, 12))

# Plot the original grayscale image
plt.subplot(2, 3, 1)
plt.title("Original Image")
plt.imshow(gray_matrix, cmap='gray')
plt.axis('off')

# Plot the low-frequency approximation image
plt.subplot(2, 3, 2)
plt.title("Approximation (Low Frequency)")
plt.imshow(low_freq_img, cmap='gray')
plt.axis('off')

# Plot the horizontal details image
plt.subplot(2, 3, 3)
plt.title("Horizontal Details")
plt.imshow(horiz_details_img, cmap='gray')
plt.axis('off')

# Plot the vertical details image
plt.subplot(2, 3, 4)
plt.title("Vertical Details")
plt.imshow(vert_details_img, cmap='gray')
plt.axis('off')

# Plot the diagonal details image
plt.subplot(2, 3, 5)
plt.title("Diagonal Details")
plt.imshow(diag_details_img, cmap='gray')
plt.axis('off')

# Adjust layout spacing and display all plots
plt.tight_layout()
plt.show()