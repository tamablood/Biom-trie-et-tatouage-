import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from mtcnn import MTCNN
from keras_facenet import FaceNet

class FaceRecognitionDL:
    def __init__(self):
        """
        Initialise le détecteur MTCNN, le modèle FaceNet et la base d'embeddings.
        """
        print("Chargement des modèles Deep Learning (MTCNN & FaceNet)...")
        self.detector = MTCNN()
        self.embedder = FaceNet()
        self.database = {}  # Stocke { 'label': [liste_des_embeddings] }

    def detect_face(self, image):
        """
        Détecte et extrait le visage avec MTCNN, redimensionné à 160x160.
        """
        # MTCNN s'attend à une image RGB
        results = self.detector.detect_faces(image)
        
        if len(results) == 0:
            return None, None
            
        # Prendre le visage avec la plus grande probabilité de confiance
        best_face = max(results, key=lambda x: x['confidence'])
        x, y, w, h = best_face['box']
        
        # MTCNN peut parfois renvoyer des coordonnées négatives si le visage sort du cadre
        x, y = abs(x), abs(y)
        
        # Extraire et redimensionner le visage (160x160 pour FaceNet)
        face_crop = image[y:y+h, x:x+w]
        face_resized = cv2.resize(face_crop, (160, 160))
        
        return face_resized, (x, y, w, h)

    def extract_embedding(self, face):
        """
        Passe le visage (160x160) dans FaceNet pour obtenir le vecteur caractéristique.
        """
        # FaceNet s'attend à un batch d'images, on ajoute une dimension
        face_expanded = np.expand_dims(face, axis=0)
        # Extraire l'embedding (vecteur numérique compact)
        embedding = self.embedder.embeddings(face_expanded)[0]
        return embedding

    def build_database(self, dataset_path):
        """
        Parcourt le dossier dataset et crée la base d'embeddings de référence.
        """
        for person_name in os.listdir(dataset_path):
            person_folder = os.path.join(dataset_path, person_name)
            if not os.path.isdir(person_folder):
                continue
                
            self.database[person_name] = []
            
            for image_name in os.listdir(person_folder):
                img_path = os.path.join(person_folder, image_name)
                image_bgr = cv2.imread(img_path)
                
                if image_bgr is None:
                    continue
                    
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                face, _ = self.detect_face(image_rgb)
                
                if face is not None:
                    emb = self.extract_embedding(face)
                    self.database[person_name].append(emb)

    def euclidean_distance(self, emb1, emb2):
        """Calcul de la distance Euclidienne."""
        return np.linalg.norm(emb1 - emb2)

    def cosine_similarity(self, emb1, emb2):
        """Calcul de la similarité Cosinus."""
        return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

    def recognize(self, image_path, metric="euclidean", threshold=0.8):
        """
        Reconnaît un visage de test par rapport à la base d'embeddings.
        """
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            return "Erreur", float('inf'), "Image introuvable", None, None
            
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        face, coords = self.detect_face(image_rgb)
        
        if face is None:
            return "Inconnu", float('inf'), "No Face Detected", image_rgb, None
            
        test_emb = self.extract_embedding(face)
        
        best_label = "Inconnu"
        best_score = float('inf') if metric == "euclidean" else -float('inf')
        
        # Comparer avec tous les visages de la base
        for label, embeddings in self.database.items():
            for db_emb in embeddings:
                if metric == "euclidean":
                    score = self.euclidean_distance(test_emb, db_emb)
                    # On cherche la distance la plus petite
                    if score < best_score:
                        best_score = score
                        best_label = label
                else: # Cosinus
                    score = self.cosine_similarity(test_emb, db_emb)
                    # On cherche la similarité la plus grande
                    if score > best_score:
                        best_score = score
                        best_label = label

        # Décision
        if metric == "euclidean":
            decision = "Match" if best_score <= threshold else "No Match"
        else: # Cosinus (le seuil est différent, ex: 0.5)
            decision = "Match" if best_score >= threshold else "No Match"
            
        if decision == "No Match":
            best_label = "Inconnu"
            
        return best_label, best_score, decision, image_rgb, coords

# --- PROGRAMME PRINCIPAL ---
if __name__ == "__main__":
    dataset_dir = "dataset"
    test_image_path = "test_image.jpg"
    
    # Choix de la méthode : "euclidean" ou "cosine"
    METRIC = "euclidean" 
    # Seuil recommandé : ~0.8 pour Euclidean, ~0.5 pour Cosine
    THRESHOLD = 0.8 
    
    model = FaceRecognitionDL()
    
    print("\nConstruction de la base d'embeddings...")
    model.build_database(dataset_dir)
    print("Base construite avec succès !")
    
    print("\nReconnaissance en cours...")
    label, score, decision, img_result, coords = model.recognize(
        test_image_path, metric=METRIC, threshold=THRESHOLD
    )
    
    print("\n--- Résultat ---")
    print(f"Identité : {label}")
    print(f"Score ({METRIC}) : {score:.4f}")
    print(f"Décision : {decision}")
    print("----------------")
    
    # Affichage
    if coords is not None and img_result is not None:
        x, y, w, h = coords
        color = (0, 255, 0) if decision == "Match" else (255, 0, 0)
        cv2.rectangle(img_result, (x, y), (x+w, y+h), color, 3)
        cv2.putText(img_result, f"{label} ({score:.2f})", (x, y-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        
        plt.figure(figsize=(6, 6))
        plt.imshow(img_result)
        plt.title("Reconnaissance Deep Learning")
        plt.axis("off")
        plt.show()