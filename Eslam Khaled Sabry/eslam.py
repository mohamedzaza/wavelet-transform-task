import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# read the image, convert to grayscale, store as float32
path = "photo_2024-05-12_02-36-54.jpg"
pic = np.asarray(Image.open(path).convert("L"), dtype=np.float32)

# drop the last row/column if the size is odd
height, width = pic.shape
pic = pic[: height - height % 2, : width - width % 2]

# split columns into even/odd, then take average and half-difference
even_c, odd_c = pic[:, 0::2], pic[:, 1::2]
avg_x = (even_c + odd_c) / 2.0
diff_x = (even_c - odd_c) / 2.0

# split rows into even/odd for both results
avg_top, avg_bot = avg_x[0::2, :], avg_x[1::2, :]
diff_top, diff_bot = diff_x[0::2, :], diff_x[1::2, :]

# the four sub-bands
approx = (avg_top + avg_bot) / 2.0     # smooth image (cA)
horiz = (avg_top - avg_bot) / 2.0      # horizontal details (cH)
vert = (diff_top + diff_bot) / 2.0     # vertical details (cV)
diag = (diff_top - diff_bot) / 2.0     # diagonal details (cD)

# titles + images to show
views = {
    "Original Image": pic,
    "Approximation (cA)": approx,
    "Horizontal Details (cH)": horiz,
    "Vertical Details (cV)": vert,
    "Diagonal Details (cD)": diag,
}

# draw everything in a 2x3 grid
plt.figure(figsize=(18, 12))
for n, (name, im) in enumerate(views.items(), start=1):
    plt.subplot(2, 3, n)
    plt.title(name)
    plt.imshow(im, cmap="gray")
    plt.axis("off")

plt.tight_layout()
plt.show()