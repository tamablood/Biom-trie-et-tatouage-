import os
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity as compare_ssim
from PIL import Image, ImageFilter, ImageOps

# --- PART 1: PREPROCESSING (Prétraitement) ---
def preprocess(image_path: str) -> np.ndarray:
    """
    Cleans and prepares a fingerprint image for comparison.
    """
    # 1. Load image and convert to grayscale (Niveaux de gris)
    img = Image.open(image_path).convert("L")
    
    # 2. Resize to exactly 300x300 pixels
    img = img.resize((300, 300))
    
    # 3. Histogram equalization (Égalisation histogramme) to improve contrast
    img = ImageOps.equalize(img)
    
    # 4. Binarization (Seuil = 128) - strict black and white
    img = img.point(lambda p: 255 if p > 128 else 0)
    
    # 5. Extract contours (FIND_EDGES) to isolate the fingerprint ridges
    img_edges = img.filter(ImageFilter.FIND_EDGES)
    
    # The TP requires returning a numpy array for the SSIM calculation
    return np.array(img_edges)


# --- PART 2: COMPARISON & DECISION ---
def verify_fingerprints(path1: str, path2: str):
    """
    Compares two fingerprints and decides if they match.
    """
    print(f"Comparing '{path1}' and '{path2}'...")
    
    # Process both images using the function we just built
    img1_processed = preprocess(path1)
    img2_processed = preprocess(path2)
    
    # Calculate Structural Similarity (SSIM)
    # data_range=255 because our pixel values go from 0 to 255
    similarity, diff_image = compare_ssim(img1_processed, img2_processed, data_range=255, full=True)
    
    print(f"SSIM Score: {similarity:.4f}")
    
    # Decision Logic (Seuil expérimental >= 0.75)
    if similarity >= 0.75:
        print("Result: ACCEPTÉE (Access Granted) - The fingerprints match.")
    else:
        print("Result: REJETÉE (Access Denied) - The fingerprints do not match.")
        
    # Optional: Display the images side-by-side to visually see the contours
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(img1_processed, cmap="gray")
    plt.title("Fingerprint 1 (Processed)")
    plt.axis("off")
    
    plt.subplot(1, 2, 2)
    plt.imshow(img2_processed, cmap="gray")
    plt.title("Fingerprint 2 (Processed)")
    plt.axis("off")
    
    plt.show()

# --- PART 3: EXECUTION ---
# Make sure you change these names to match the actual images in your folder!
image_file_1 = "fingerprint1.jpg" 
image_file_2 = "fingerprint2.jpg"

# Run the system
verify_fingerprints(image_file_1, image_file_2)