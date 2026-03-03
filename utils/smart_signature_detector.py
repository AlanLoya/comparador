import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from scipy.ndimage import label, find_objects
import os

class SmartSignatureDetector:
    """
    Detector inteligente de firmas basado en características morfológicas
    No depende de posiciones fijas, analiza la imagen completa
    """
    
    def __init__(self):
        self.MIN_SIGNATURE_AREA_RATIO = 0.01  # 1% del área total
        self.MAX_SIGNATURE_AREA_RATIO = 0.15  # 15% del área total
        self.MIN_ASPECT_RATIO = 1.5  # Las firmas son más anchas que altas
        self.MAX_ASPECT_RATIO = 5.0
        
    def detect_signature(self, image):
        """
        Detecta la ubicación de la firma en una imagen
        Retorna: (x, y, w, h) o None si no detecta
        """
        # Preprocesamiento
        gray = self._preprocess(image)
        
        # Método 1: Detección por bordes y conectividad
        candidates = self._detect_by_connected_components(gray)
        
        # Método 2: Detección por textura
        texture_candidates = self._detect_by_texture(gray)
        
        # Método 3: Detección por densidad de tinta
        ink_candidates = self._detect_by_ink_density(gray)
        
        # Combinar candidatos
        all_candidates = candidates + texture_candidates + ink_candidates
        
        if not all_candidates:
            return None
        
        # Evaluar y seleccionar el mejor candidato
        best_candidate = self._evaluate_candidates(all_candidates, gray)
        
        return best_candidate
    
    def _preprocess(self, img):
        """Preprocesamiento básico"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()
        
        # Mejorar contraste
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Reducir ruido
        denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
        
        return denoised
    
    def _detect_by_connected_components(self, gray):
        """
        Detecta regiones candidatas basándose en componentes conectados
        Las firmas suelen ser regiones conectadas de tinta
        """
        # Binarizar
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Encontrar componentes conectados
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, 8, cv2.CV_32S)
        
        candidates = []
        height, width = gray.shape
        total_area = height * width
        
        for i in range(1, num_labels):  # i=0 es el fondo
            area = stats[i, cv2.CC_STAT_AREA]
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            
            # Filtrar por tamaño
            area_ratio = area / total_area
            aspect_ratio = w / h if h > 0 else 0
            
            if (self.MIN_SIGNATURE_AREA_RATIO < area_ratio < self.MAX_SIGNATURE_AREA_RATIO and
                self.MIN_ASPECT_RATIO < aspect_ratio < self.MAX_ASPECT_RATIO):
                
                # Calcular score basado en características
                score = self._calculate_component_score(binary[y:y+h, x:x+w], area_ratio, aspect_ratio)
                candidates.append({
                    'bbox': (x, y, w, h),
                    'score': score,
                    'method': 'connected_components'
                })
        
        return candidates
    
    def _detect_by_texture(self, gray):
        """
        Detecta por textura usando Local Binary Patterns
        Las firmas tienen una textura diferente al texto impreso
        """
        # Parámetros para LBP
        radius = 3
        n_points = 8 * radius
        
        # Calcular LBP
        lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
        
        # Normalizar
        lbp = (lbp / lbp.max() * 255).astype(np.uint8)
        
        # Umbralizar para obtener regiones de interés
        _, binary = cv2.threshold(lbp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Operaciones morfológicas para unir regiones cercanas
        kernel = np.ones((5,5), np.uint8)
        dilated = cv2.dilate(binary, kernel, iterations=2)
        
        # Encontrar contornos
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        candidates = []
        height, width = gray.shape
        total_area = height * width
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            area_ratio = area / total_area
            aspect_ratio = w / h if h > 0 else 0
            
            if (self.MIN_SIGNATURE_AREA_RATIO < area_ratio < self.MAX_SIGNATURE_AREA_RATIO and
                self.MIN_ASPECT_RATIO < aspect_ratio < self.MAX_ASPECT_RATIO):
                
                # Analizar la textura de la región
                region = gray[y:y+h, x:x+w]
                texture_score = self._analyze_texture(region)
                
                candidates.append({
                    'bbox': (x, y, w, h),
                    'score': texture_score,
                    'method': 'texture'
                })
        
        return candidates
    
    def _detect_by_ink_density(self, gray):
        """
        Detecta por densidad de tinta
        Las firmas tienen una densidad característica
        """
        # Binarizar
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Calcular mapa de densidad
        kernel_size = 20
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        density_map = cv2.boxFilter(binary, -1, (kernel_size, kernel_size))
        
        # Umbralizar el mapa de densidad
        _, high_density = cv2.threshold(density_map, 30, 255, cv2.THRESH_BINARY)
        high_density = high_density.astype(np.uint8)
        
        # Encontrar regiones de alta densidad
        contours, _ = cv2.findContours(high_density, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        candidates = []
        height, width = gray.shape
        total_area = height * width
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            area_ratio = area / total_area
            
            if self.MIN_SIGNATURE_AREA_RATIO < area_ratio < self.MAX_SIGNATURE_AREA_RATIO:
                # Analizar la distribución de tinta
                region = binary[y:y+h, x:x+w]
                ink_ratio = np.sum(region > 0) / region.size
                
                # Las firmas típicamente tienen entre 10% y 40% de tinta
                if 0.1 < ink_ratio < 0.4:
                    score = ink_ratio * 100
                    candidates.append({
                        'bbox': (x, y, w, h),
                        'score': score,
                        'method': 'ink_density'
                    })
        
        return candidates
    
    def _calculate_component_score(self, region, area_ratio, aspect_ratio):
        """Calcula un score para un componente"""
        # Factores de puntuación
        area_score = 1 - abs(area_ratio - 0.05) / 0.05  # Óptimo ~5% del área
        aspect_score = 1 - abs(aspect_ratio - 3) / 2    # Óptimo aspect ratio ~3
        
        # Analizar forma del contorno
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            main_contour = max(contours, key=cv2.contourArea)
            perimeter = cv2.arcLength(main_contour, True)
            area = cv2.contourArea(main_contour)
            
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                # Las firmas no son circulares (valores bajos de circularidad)
                shape_score = 1 - circularity
            else:
                shape_score = 0.5
        else:
            shape_score = 0.5
        
        # Combinar scores
        final_score = (area_score * 0.3 + aspect_score * 0.3 + shape_score * 0.4) * 100
        return final_score
    
    def _analyze_texture(self, region):
        """Analiza la textura de una región"""
        # Calcular varianza local
        local_var = cv2.Laplacian(region, cv2.CV_64F).var()
        
        # Calcular frecuencia de bordes
        edges = cv2.Canny(region, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Las firmas tienen alta varianza y densidad de bordes media
        texture_score = (local_var / 1000) * 0.5 + (edge_density * 100) * 0.5
        return min(texture_score, 100)
    
    def _evaluate_candidates(self, candidates, gray):
        """
        Evalúa todos los candidatos y selecciona el mejor
        """
        if not candidates:
            return None
        
        # Ordenar por score
        candidates.sort(key=lambda x: x['score'], reverse=True)
        
        # Tomar el mejor candidato
        best = candidates[0]
        
        # Verificar si el score es suficientemente bueno
        if best['score'] < 30:  # Umbral mínimo
            return None
        
        x, y, w, h = best['bbox']
        
        # Expandir ligeramente la región para capturar la firma completa
        expand_x = int(w * 0.1)
        expand_y = int(h * 0.1)
        
        x = max(0, x - expand_x)
        y = max(0, y - expand_y)
        w = min(gray.shape[1] - x, w + 2 * expand_x)
        h = min(gray.shape[0] - y, h + 2 * expand_y)
        
        print(f"✅ Mejor candidato detectado por: {best['method']} (score: {best['score']:.2f})")
        
        return (x, y, w, h)
    