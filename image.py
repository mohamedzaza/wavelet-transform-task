import pywt
from PIL import Image

img = pywt.data.camera()
Image.fromarray(img).save("cameraman.png")