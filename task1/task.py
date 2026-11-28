import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

img = Image.open("WhatsApp Image 2026-11-27 at 7.01.55 PM (1).jpeg").convert("L")
img_array = np.array(img, dtype=float)

rows, cols = img_array.shape

if cols % 2 != 0:
    img_array = img_array[:, :-1]
    cols -= 1

row_average = np.zeros((rows, cols // 2))
row_detail = np.zeros((rows, cols // 2))

for i in range(rows):
    for j in range(0, cols, 2):
        x1 = img_array[i, j]
        x2 = img_array[i, j + 1]

        A = (x1 + x2) / 2
        D = (x1 - x2) / 2

        row_average[i, j // 2] = A
        row_detail[i, j // 2] = D

rows2, cols2 = row_average.shape

if rows2 % 2 != 0:
    row_average = row_average[:-1, :]
    row_detail = row_detail[:-1, :]
    rows2 -= 1

LL = np.zeros((rows2 // 2, cols2))
LH = np.zeros((rows2 // 2, cols2))
HL = np.zeros((rows2 // 2, cols2))
HH = np.zeros((rows2 // 2, cols2))

for j in range(cols2):
    for i in range(0, rows2, 2):

        x1 = row_average[i, j]
        x2 = row_average[i + 1, j]

        A = (x1 + x2) / 2
        D = (x1 - x2) / 2

        LL[i // 2, j] = A
        LH[i // 2, j] = D

        x1 = row_detail[i, j]
        x2 = row_detail[i + 1, j]

        A = (x1 + x2) / 2
        D = (x1 - x2) / 2

        HL[i // 2, j] = A
        HH[i // 2, j] = D

plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.title("Original")
plt.imshow(img_array, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.title("LL - Approximation")
plt.imshow(LL, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.title("LH - Horizontal Details")
plt.imshow(LH, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.title("HL - Vertical Details")
plt.imshow(HL, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.title("HH - Diagonal Details")
plt.imshow(HH, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()