import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics.pairwise import cosine_similarity
from .image_processor import ImageProcessor

class SignatureComparator:
    def __init__(self):
        self.processor = ImageProcessor()
    
    def compare_signatures(self, signature1, signature2, method='ensemble'):
        """
        Compara dos firmas usando múltiples métodos y retorna un score
        """
        # Asegurar mismo tamaño para comparación
        sig1_resized, sig2_resized = self._resize_to_common(signature1, signature2)
        
        scores = {}
        
        # Método 1: SSIM (Structural Similarity)
        scores['ssim'] = self._compare_ssim(sig1_resized, sig2_resized)
        
        # Método 2: SIFT Features
        scores['sift'] = self._compare_sift(signature1, signature2)
        
        # Método 3: ORB Features
        scores['orb'] = self._compare_orb(signature1, signature2)
        
        # Método 4: Histogram Correlation
        scores['histogram'] = self._compare_histograms(signature1, signature2)
        
        # Método 5: Contour Similarity
        scores['contour'] = self._compare_contours(signature1, signature2)
        
        # Calcular score final ponderado
        final_score = self._calculate_weighted_score(scores)
        
        return {
            'final_score': final_score,
            'detailed_scores': scores,
            'is_similar': final_score > 0.6
        }
    
    def _resize_to_common(self, img1, img2, size=(300, 150)):
        """Redimensiona ambas imágenes al mismo tamaño"""
        img1_resized = cv2.resize(img1, size)
        img2_resized = cv2.resize(img2, size)
        return img1_resized, img2_resized
    
    def _compare_ssim(self, img1, img2):
        """Comparación estructural SSIM"""
        score, _ = ssim(img1, img2, full=True)
        return float(score)
    
    def _compare_sift(self, img1, img2):
        """Comparación usando SIFT features"""
        sift = cv2.SIFT_create()
        
        kp1, des1 = sift.detectAndCompute(img1, None)
        kp2, des2 = sift.detectAndCompute(img2, None)
        
        if des1 is None or des2 is None:
            return 0.0
        
        # Usar FLANN matcher
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        
        matches = flann.knnMatch(des1, des2, k=2)
        
        # Calcular good matches usando Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)
        
        # Calcular score
        if len(kp1) > 0 and len(kp2) > 0:
            score = len(good_matches) / max(len(kp1), len(kp2))
            return min(score, 1.0)
        
        return 0.0
    
    def _compare_orb(self, img1, img2):
        """Comparación usando ORB features"""
        orb = cv2.ORB_create()
        
        kp1, des1 = orb.detectAndCompute(img1, None)
        kp2, des2 = orb.detectAndCompute(img2, None)
        
        if des1 is None or des2 is None:
            return 0.0
        
        # Usar BFMatcher
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        
        # Calcular score basado en matches
        if len(matches) > 0:
            # Ordenar por distancia
            matches = sorted(matches, key=lambda x: x.distance)
            
            # Tomar los mejores matches
            good_matches = [m for m in matches if m.distance < 50]
            
            score = len(good_matches) / max(len(kp1), len(kp2))
            return min(score, 1.0)
        
        return 0.0
    
    def _compare_histograms(self, img1, img2):
        """Compara histogramas de las imágenes"""
        hist1 = cv2.calcHist([img1], [0], None, [256], [0, 256])
        hist2 = cv2.calcHist([img2], [0], None, [256], [0, 256])
        
        # Normalizar histogramas
        hist1 = cv2.normalize(hist1, hist1).flatten()
        hist2 = cv2.normalize(hist2, hist2).flatten()
        
        # Calcular correlación
        correlation = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        
        # Normalizar a [0, 1]
        return (correlation + 1) / 2
    
    def _compare_contours(self, img1, img2):
        """Compara contornos principales"""
        contours1 = self.processor.extract_contours(img1)
        contours2 = self.processor.extract_contours(img2)
        
        if not contours1 or not contours2:
            return 0.0
        
        # Obtener el contorno más grande (probablemente la firma principal)
        main_contour1 = max(contours1, key=cv2.contourArea)
        main_contour2 = max(contours2, key=cv2.contourArea)
        
        # Calcular similitud usando momentos de Hu
        hu1 = cv2.HuMoments(cv2.moments(main_contour1)).flatten()
        hu2 = cv2.HuMoments(cv2.moments(main_contour2)).flatten()
        
        # Transformar logarítmica para mejor comparación
        hu1 = -np.sign(hu1) * np.log10(np.abs(hu1) + 1e-10)
        hu2 = -np.sign(hu2) * np.log10(np.abs(hu2) + 1e-10)
        
        # Calcular similitud
        similarity = 1 - np.sum(np.abs(hu1 - hu2)) / 10
        return max(0, min(similarity, 1))
    
    def _calculate_weighted_score(self, scores):
        """Calcula score ponderado basado en confianza de cada método"""
        weights = {
            'ssim': 0.25,
            'sift': 0.20,
            'orb': 0.15,
            'histogram': 0.20,
            'contour': 0.20
        }
        
        weighted_sum = sum(scores[method] * weights[method] 
                          for method in weights.keys())
        
        return round(weighted_sum, 4)