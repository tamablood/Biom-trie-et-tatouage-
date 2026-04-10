import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import euclidean

class FaceVerificationSystem:
    def __init__(self):
        # Initialize the Viola-Jones face detector using OpenCV's built-in cascade file
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.reference_hist = None
        self.reference_image = None

    def detect_face(self, image):
        """Detects faces and returns the coordinates of the largest one."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) 
        
        # Viola-Jones parameters: scaleFactor=1.1, minNeighbors=5, minSize=(30,30)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        
        if len(faces) == 0:
            return None # No face found
            
        # If multiple faces, keep the largest one (width * height)
        largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
        return largest_face

    def extract_lbp_features(self, face_image):
        """Implements the Local Binary Patterns (LBP) algorithm manually."""
        height, width = face_image.shape
        lbp_image = np.zeros((height, width), dtype=np.uint8)
        
        # Loop through each pixel (excluding the 1-pixel border)
        for i in range(1, height - 1):
            for j in range(1, width - 1):
                center = face_image[i, j]
                code = 0
                
                # Compare with 8 neighbors and build the binary code
                # Top-Left, Top, Top-Right, Right, Bottom-Right, Bottom, Bottom-Left, Left
                code |= (face_image[i-1, j-1] >= center) << 7
                code |= (face_image[i-1, j] >= center) << 6
                code |= (face_image[i-1, j+1] >= center) << 5
                code |= (face_image[i, j+1] >= center) << 4
                code |= (face_image[i+1, j+1] >= center) << 3
                code |= (face_image[i+1, j] >= center) << 2
                code |= (face_image[i+1, j-1] >= center) << 1
                code |= (face_image[i, j-1] >= center) << 0
                
                lbp_image[i, j] = code
                
        # Calculate the normalized histogram (256 bins)
        hist, _ = np.histogram(lbp_image.ravel(), bins=256, range=(0, 256))
        hist = hist.astype("float")
        hist /= (hist.sum() + 1e-7) # Normalize
        
        return hist

    def setup_reference(self, image_path):
        """Loads and registers the authorized reference face."""
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.reference_image = img_rgb.copy()
        
        face_coords = self.detect_face(img)
        if face_coords is None:
            print("Error: No face detected in the reference image!")
            return False
            
        x, y, w, h = face_coords
        
        # Crop to the face, convert to gray, and resize to 128x128
        face_crop = cv2.cvtColor(img[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(face_crop, (128, 128))
        
        # Extract and store LBP features
        self.reference_hist = self.extract_lbp_features(face_resized)
        
        # Draw a green rectangle on the reference image for display later
        cv2.rectangle(self.reference_image, (x, y), (x+w, y+h), (0, 255, 0), 3)
        return True

    def verify_face(self, image_path, threshold=0.75):
        """Verifies a test image against the reference."""
        if self.reference_hist is None:
            print("System not configured. Run setup_reference first.")
            return None, None, None
            
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        face_coords = self.detect_face(img)
        if face_coords is None:
            print("No face detected in the test image.")
            return False, 0.0, img_rgb
            
        x, y, w, h = face_coords
        
        # Crop, convert to gray, and resize to 128x128
        face_crop = cv2.cvtColor(img[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(face_crop, (128, 128))
        
        # Extract features
        test_hist = self.extract_lbp_features(face_resized)
        
        # Calculate normalized chi-square distance
        distance = np.sum(((self.reference_hist - test_hist) ** 2) / (self.reference_hist + test_hist + 1e-8))
        similarity = 1 / (1 + distance)
        
        # Decision
        is_match = similarity >= threshold
        
        # Draw rectangle (Green if match, Red if no match)
        color = (0, 255, 0) if is_match else (255, 0, 0)
        cv2.rectangle(img_rgb, (x, y), (x+w, y+h), color, 3)
        
        return is_match, similarity, img_rgb

# --- PROGRAMME PRINCIPAL (MAIN) ---
if __name__ == "__main__":
    # Define your image paths here
    ref_image_path = "face-reference.jpg"
    test_image_path = "test-image.jpg"
    
    # 1. Initialize the system
    system = FaceVerificationSystem()
    print("Initializing Facial Verification System...")
    
    # 2. Configure reference face
    print(f"Setting up reference profile from: {ref_image_path}")
    success = system.setup_reference(ref_image_path)
    
    if success:
        # 3. Verify test face
        print(f"Verifying access for: {test_image_path}")
        # Using a stricter threshold to reject different faces
        is_match, similarity, test_img_result = system.verify_face(test_image_path, threshold=0.85)
        
        # 4. Display results in console
        print("-" * 30)
        print(f"Similarity Score: {similarity:.4f}")
        if is_match:
            print("Status: VISAGES CORRESPONDANTS (Match) - Access Granted")
            status_text = "Match"
        else:
            print("Status: VISAGES DIFFÉRENTS (No Match) - Access Denied")
            status_text = "No Match"
        print("-" * 30)
        
        # 5. Display images with matplotlib
        plt.figure(figsize=(10, 5))
        
        # Reference Image
        plt.subplot(1, 2, 1)
        plt.imshow(system.reference_image)
        plt.title("Reference Face")
        plt.axis("off")
        
        # Test Image
        plt.subplot(1, 2, 2)
        plt.imshow(test_img_result)
        plt.title(f"Test Face: {status_text}\nSim: {similarity:.2f}")
        plt.axis("off")
        
        plt.tight_layout()
        plt.show()