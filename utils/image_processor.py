import cv2
import numpy as np
from PIL import Image
import os
from config import Config

class ImageProcessor:
    @staticmethod
    def load_image(image_path):
        """Carga una imagen desde archivo"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"No se encuentra la imagen: {image_path}")
        
        # Verificar formato
        ext = os.path.splitext(image_path)[1].lower()
        if ext not in Config.IMAGE_FORMATS:
            raise ValueError(f"Formato no soportado: {ext}")
        
        # Cargar imagen con OpenCV
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"No se pudo cargar la imagen: {image_path}")
        
        return img
    
    @staticmethod
    def preprocess_signature(img):
        """Preprocesa una firma para mejorar la comparación"""
        # Convertir a escala de grises
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()
        
        # Redimensionar manteniendo aspecto
        height, width = gray.shape[:2]
        if height > Config.MAX_IMAGE_SIZE[0] or width > Config.MAX_IMAGE_SIZE[1]:
            scale = min(Config.MAX_IMAGE_SIZE[0]/height, 
                       Config.MAX_IMAGE_SIZE[1]/width)
            new_size = (int(width * scale), int(height * scale))
            gray = cv2.resize(gray, new_size)
        
        # Aplicar umbral adaptativo para binarizar
        binary = cv2.adaptiveThreshold(gray, 255, 
                                      cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, 11, 2)
        
        # Eliminar ruido
        kernel = np.ones((2,2), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        return cleaned
    
    @staticmethod
    def extract_contours(binary_img):
        """Extrae los contornos principales de la firma"""
        contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, 
                                      cv2.CHAIN_APPROX_SIMPLE)
        return contours