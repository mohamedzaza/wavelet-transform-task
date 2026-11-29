import numpy as np
import matplotlib.pyplot as plt
import pywt
from PIL import Image

grayscale_image = np.array(Image.open("./car.jpg").convert("L"))

wavelet_type = "haar"
approx_coeffs, (horizontal_coeffs, vertical_coeffs, diagonal_coeffs) = pywt.dwt2(
    grayscale_image, wavelet_type
)

zero_matrix = np.zeros_like(approx_coeffs)

low_freq_image = pywt.idwt2((approx_coeffs, (None, None, None)), wavelet_type)
horizontal_edges = pywt.idwt2((zero_matrix, (horizontal_coeffs, None, None)), wavelet_type)
vertical_edges = pywt.idwt2((zero_matrix, (None, vertical_coeffs, None)), wavelet_type)
diagonal_edges = pywt.idwt2((zero_matrix, (None, None, diagonal_coeffs)), wavelet_type)

results = [
    ("Original Image", grayscale_image),
    ("Approximation (Low Frequency)", low_freq_image),
    ("Horizontal Details", horizontal_edges),
    ("Vertical Details", vertical_edges),
    ("Diagonal Details", diagonal_edges),
]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for idx, (title, image_data) in enumerate(results):
    axes[idx].imshow(image_data, cmap="gray")
    axes[idx].set_title(title)
    axes[idx].axis("off")

axes[-1].axis("off")

plt.tight_layout()
plt.show()