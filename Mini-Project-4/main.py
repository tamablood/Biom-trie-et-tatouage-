import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

class FaceRecognitionPCA:
    def __init__(self, n_components=30):
        """
        Initialise le détecteur Viola-Jones, le nombre de composantes
        et les variables internes du modèle PCA.
        """
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.n_components = n_components
        
        # Variables internes
        self.mean = None
        self.eigenvectors = None
        self.projected_X = None
        self.labels = []
        self.label_names = {} # Map index to folder name

    def detect_face(self, image):
        """
        Détecte le visage, le convertit en niveaux de gris et le redimensionne (100x100).
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        
        if len(faces) == 0:
            return None, None
            
        # Sélection du plus grand visage
        x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
        face_crop = gray[y:y+h, x:x+w]
        face_resized = cv2.resize(face_crop, (100, 100))
        
        return face_resized, (x, y, w, h)

    def load_dataset(self, dataset_path):
        """
        Parcourt le dossier dataset, détecte les visages, vectorise et stocke dans X.
        """
        X_list = []
        label_idx = 0
        
        print("Chargement du dataset d'entraînement...")
        for person_name in os.listdir(dataset_path):
            person_folder = os.path.join(dataset_path, person_name)
            if not os.path.isdir(person_folder):
                continue
                
            self.label_names[label_idx] = person_name
            
            for image_name in os.listdir(person_folder):
                img_path = os.path.join(person_folder, image_name)
                image = cv2.imread(img_path)
                
                if image is None:
                    continue
                    
                face, _ = self.detect_face(image)
                if face is not None:
                    # Vectoriser l'image (100x100 -> vecteur 1D de 10000)
                    face_vector = face.flatten()
                    X_list.append(face_vector)
                    self.labels.append(label_idx)
                    
            label_idx += 1
            
        X = np.array(X_list, dtype=np.float32)
        self.labels = np.array(self.labels)
        return X

    def compute_pca(self, X):
        """
        Calcule la moyenne, centre les données, calcule la covariance 
        et extrait les vecteurs propres.
        """
        print("Calcul de la PCA en cours...")
        # 1. Calcul de la moyenne
        self.mean = np.mean(X, axis=0)
        
        # 2. Centrage des données
        X_centered = X - self.mean
        
        # 3. Calcul de la covariance (Astuce mathématique pour éviter RAM saturée)
        # On calcule la matrice de covariance réduite (NxN au lieu de DxD)
        covariance = np.cov(X_centered, rowvar=True)
        
        # 4. Valeurs et vecteurs propres
        eigenvalues, eigenvectors_reduced = np.linalg.eigh(covariance)
        
        # 5. Tri décroissant
        idx = np.argsort(eigenvalues)[::-1]
        eigenvectors_reduced = eigenvectors_reduced[:, idx]
        
        # Conversion dans l'espace d'origine et normalisation
        eigenvectors = np.dot(X_centered.T, eigenvectors_reduced)
        eigenvectors = eigenvectors / np.linalg.norm(eigenvectors, axis=0)
        
        # 6. Sélection des n_components (k)
        self.eigenvectors = eigenvectors[:, :self.n_components]
        
        # Projeter la base d'entraînement pour référence future
        self.projected_X = self.project(X)

    def project(self, X_input):
        """
        Projette un ou plusieurs visages dans l'espace PCA de dimension réduite.
        """
        # Centrer l'entrée avec la moyenne d'entraînement
        X_centered = X_input - self.mean
        # Projection : Y = X * V
        return np.dot(X_centered, self.eigenvectors)

    def recognize(self, image_path, threshold):
        """
        Détecte, projette et compare un visage test à la base de données.
        """
        image = cv2.imread(image_path)
        if image is None:
            return None, float('inf'), "Image Error", image
            
        face, coords = self.detect_face(image)
        if face is None:
            return None, float('inf'), "No Face Detected", image
            
        # Vectorisation et Projection
        face_vector = face.flatten()
        projected_face = self.project(face_vector)
        
        # Calcul de la distance Euclidienne minimale
        distances = np.linalg.norm(self.projected_X - projected_face, axis=1)
        min_dist_idx = np.argmin(distances)
        min_distance = distances[min_dist_idx]
        
        # Décision
        predicted_label_idx = self.labels[min_dist_idx]
        identity = self.label_names[predicted_label_idx]
        
        decision = "Match" if min_distance <= threshold else "No Match"
        if decision == "No Match":
            identity = "Inconnu"
            
        return identity, min_distance, decision, coords, image

# --- PROGRAMME PRINCIPAL (MAIN) ---
if __name__ == "__main__":
    # Paramètres
    DATASET_FOLDER = "dataset"
    TEST_IMAGE = "test_image.jpg"
    K_COMPONENTS = 30 # Vous pouvez tester 10, 20 ou 50
    SEUIL_DISTANCE = 3500.0 # Seuil expérimental à ajuster
    
    # 1. Initialisation
    system = FaceRecognitionPCA(n_components=K_COMPONENTS)
    
    # 2. Préparation et entraînement
    if os.path.exists(DATASET_FOLDER):
        X_train = system.load_dataset(DATASET_FOLDER)
        if len(X_train) > 0:
            system.compute_pca(X_train)
            print("Modèle PCA entraîné avec succès !")
        else:
            print("Erreur : Aucun visage trouvé dans le dossier dataset.")
            exit()
    else:
        print("Erreur : Dossier 'dataset' introuvable.")
        exit()
        
    # 3. Test et Reconnaissance
    if os.path.exists(TEST_IMAGE):
        identity, distance, decision, coords, img_result = system.recognize(TEST_IMAGE, SEUIL_DISTANCE)
        
        # 4. Affichage dans la console
        print("-" * 30)
        print(f"Identité prédite : {identity}")
        print(f"Distance minimale : {distance:.2f}")
        print(f"Décision finale : {decision}")
        print("-" * 30)
        
        # 5. Affichage Image
        if coords is not None:
            x, y, w, h = coords
            color = (0, 255, 0) if decision == "Match" else (0, 0, 255)
            cv2.rectangle(img_result, (x, y), (x+w, y+h), color, 3)
            
            text = f"{identity} (Dist: {distance:.0f})"
            cv2.putText(img_result, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            img_rgb = cv2.cvtColor(img_result, cv2.COLOR_BGR2RGB)
            plt.figure(figsize=(6, 6))
            plt.imshow(img_rgb)
            plt.title(f"Résultat : {decision}")
            plt.axis("off")
            plt.show()
    else:
        print(f"Erreur : Image de test '{TEST_IMAGE}' introuvable.")