import cv2
import numpy as np
import random

# ==========================================
# FONCTIONS UTILITAIRES : Texte <-> Binaire
# ==========================================
def text_to_binary(text):
    """Convertit une chaîne de caractères en une liste de bits (0 et 1)."""
    binary_message = ''.join([format(ord(char), '08b') for char in text])
    return [int(bit) for bit in binary_message]

def binary_to_text(binary_list):
    """Convertit une liste de bits en chaîne de caractères."""
    chars = []
    for i in range(0, len(binary_list), 8):
        byte = binary_list[i:i+8]
        chars.append(chr(int(''.join(map(str, byte)), 2)))
    return ''.join(chars)

# ==========================================
# PARTIE 1 : LSB Niveau de Gris (Grayscale)
# ==========================================
def embed_lsb_gray(image_path, message, output_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Erreur: Image {image_path} introuvable.")
        return
        
    bits = text_to_binary(message)
    pixels = img.flatten()
    
    if len(bits) > len(pixels):
        raise ValueError("L'image est trop petite pour contenir ce message.")
        
    # Modifier le bit de poids faible (LSB)
    for i in range(len(bits)):
        # Effacer le dernier bit (pixel & ~1) et insérer le nouveau bit (| bits[i])
        pixels[i] = (pixels[i] & 0xFE) | bits[i]
        
    img_stego = pixels.reshape(img.shape)
    cv2.imwrite(output_path, img_stego)

def extract_lsb_gray(image_path, msg_len):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    pixels = img.flatten()
    
    num_bits = msg_len * 8
    extracted_bits = []
    
    # Extraire le LSB (pixel & 1)
    for i in range(num_bits):
        extracted_bits.append(pixels[i] & 1)
        
    return binary_to_text(extracted_bits)

# ==========================================
# PARTIE 2 : LSB RGB (Couleur)
# ==========================================
def embed_lsb_rgb(image_path, message, output_path):
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    bits = text_to_binary(message)
    pixels = img.flatten() # Aplati les canaux R, G, B séquentiellement
    
    if len(bits) > len(pixels):
        raise ValueError("L'image est trop petite pour ce message.")
        
    for i in range(len(bits)):
        pixels[i] = (pixels[i] & 0xFE) | bits[i]
        
    img_stego = pixels.reshape(img.shape)
    cv2.imwrite(output_path, img_stego)

def extract_lsb_rgb(image_path, msg_len):
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    pixels = img.flatten()
    
    num_bits = msg_len * 8
    extracted_bits = []
    
    for i in range(num_bits):
        extracted_bits.append(pixels[i] & 1)
        
    return binary_to_text(extracted_bits)

# ==========================================
# PARTIE 3 : LSB avec Clé Secrète
# ==========================================
def embed_lsb_key(image_path, message, output_path, key):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    bits = text_to_binary(message)
    pixels = img.flatten()
    
    if len(bits) > len(pixels):
        raise ValueError("L'image est trop petite pour ce message.")
        
    # Initialiser le générateur aléatoire avec la clé secrète
    random.seed(key)
    # Sélectionner des positions aléatoires uniques
    positions = random.sample(range(len(pixels)), len(bits))
    
    for i, pos in enumerate(positions):
        pixels[pos] = (pixels[pos] & 0xFE) | bits[i]
        
    img_stego = pixels.reshape(img.shape)
    cv2.imwrite(output_path, img_stego)

def extract_lsb_key(image_path, msg_len, key):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    pixels = img.flatten()
    num_bits = msg_len * 8
    
    # Générer la MÊME séquence de positions grâce à la clé
    random.seed(key)
    positions = random.sample(range(len(pixels)), num_bits)
    
    extracted_bits = []
    for pos in positions:
        extracted_bits.append(pixels[pos] & 1)
        
    return binary_to_text(extracted_bits)

# ==========================================
# PROGRAMME PRINCIPAL
# ==========================================
def main():
    message = "bonjour"
    print("--- Début du Tatouage LSB ---")
    
    # PARTIE 1 : Niveau de Gris
    print("\n1. Test LSB Niveau de Gris...")
    embed_lsb_gray("input.png", message, "gray_output.png")
    extracted_gray = extract_lsb_gray("gray_output.png", len(message))
    print(f"Message extrait : {extracted_gray}")
    
    # PARTIE 2 : RGB
    print("\n2. Test LSB RGB...")
    embed_lsb_rgb("input.png", message, "rgb_output.png")
    extracted_rgb = extract_lsb_rgb("rgb_output.png", len(message))
    print(f"Message extrait : {extracted_rgb}")
    
    # PARTIE 3 : Clé Secrète
    print("\n3. Test LSB avec Clé Secrète (Clé=42)...")
    embed_lsb_key("input.png", message, "key_output.png", key=42)
    
    # Extraction avec la bonne clé
    extracted_key_correct = extract_lsb_key("key_output.png", len(message), key=42)
    print(f"Extraction avec clé correcte (42) : {extracted_key_correct}")
    
    # Extraction avec une mauvaise clé (pour montrer la sécurité)
    try:
        extracted_key_wrong = extract_lsb_key("key_output.png", len(message), key=99)
        print(f"Extraction avec clé incorrecte (99) : {extracted_key_wrong}")
    except Exception as e:
        print("Extraction avec clé incorrecte : Échec (Comportement attendu)")

if __name__ == "__main__":
    main()