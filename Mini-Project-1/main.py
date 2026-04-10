from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import matplotlib.pyplot as plt

img = Image.open("im.jpg")

plt.figure()
plt.imshow(img)

plt.axis("off")

img.save("results1/image_originale.png")

img_resized = img.resize((200, 200))

plt.figure()

plt.subplot(1, 2, 1) # (1 row, 2 columns, position 1)
plt.imshow(img)
plt.axis("off")

plt.subplot(1, 2, 2) # (1 row, 2 columns, position 2)
plt.imshow(img_resized)
plt.axis("off")

img_resized.save("results1/image_redimensionnee.png")

enhancer = ImageEnhance.Brightness(img)

img_bright = enhancer.enhance(1.5)

plt.figure()

plt.subplot(1, 2, 1)
plt.imshow(img)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img_bright)
plt.axis("off")

img_bright.save("results1/image_luminosite_augmente.png")

img_gray = img.convert("L")

plt.figure()

plt.subplot(1, 2, 1)
plt.imshow(img)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img_gray, cmap="gray")
plt.axis("off")

img_gray.save("results1/image_gris.png")


threshold = 128

img_binary = img_gray.point(lambda p: 255 if p > threshold else 0)

plt.figure()

plt.subplot(1, 2, 1)
plt.imshow(img_gray, cmap="gray")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img_binary, cmap="gray")
plt.axis("off")

img_binary.save("results1/image_binarisee.png")

img_edges = img_gray.filter(ImageFilter.FIND_EDGES)

plt.figure()

plt.subplot(1, 2, 1)
plt.imshow(img_gray, cmap="gray")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img_edges, cmap="gray")
plt.axis("off")

img_edges.save("results1/image_contours.png")

img_blur1 = img.filter(ImageFilter.GaussianBlur(radius=1))
img_blur2 = img.filter(ImageFilter.GaussianBlur(radius=2))
img_blur3 = img.filter(ImageFilter.GaussianBlur(radius=3))

plt.figure(figsize=(10, 3)) 

plt.subplot(1, 4, 1)
plt.imshow(img)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(img_blur1)
plt.title("Radius 1")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(img_blur2)
plt.title("Radius 2")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(img_blur3)
plt.title("Radius 3")
plt.axis("off")

img_blur3.save("results1/image_flou_gaussien.png")

hist_data = img_gray.histogram()

plt.figure()

plt.plot(hist_data, color="black")

plt.savefig("results1/image_histogramme.png")


img_eq = ImageOps.equalize(img_gray)

plt.figure()

plt.subplot(1, 2, 1)
plt.imshow(img_gray, cmap="gray")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img_eq, cmap="gray")
plt.axis("off")

img_eq.save("results1/image_egalisee.png")