import cv2
import numpy as np
import os
from datetime import datetime
from .smart_signature_detector import SmartSignatureDetector

class SignatureExtractor:
    def __init__(self, save_extracted=True, output_dir="extracted_signatures"):
        self.save_extracted = save_extracted
        self.output_dir = output_dir
        self.detector = SmartSignatureDetector()
        
        if self.save_extracted:
            os.makedirs(self.output_dir, exist_ok=True)
    
    def extract_from_ine(self, ine_image_path, save_region=True):
        """
        Extrae la firma usando detección inteligente
        """
        # Cargar imagen
        img = cv2.imread(ine_image_path)
        if img is None:
            raise ValueError(f"No se pudo cargar la imagen: {ine_image_path}")
        
        print("🔍 Detectando firma inteligentemente...")
        
        # Detectar firma
        signature_region = self.detector.detect_signature(img)
        
        if signature_region is None:
            print("⚠️ No se detectó firma automáticamente")
            return None
        
        # Extraer y procesar
        x, y, w, h = signature_region
        signature_roi = img[y:y+h, x:x+w]
        signature_processed = self._preprocess_signature(signature_roi)
        
        # Guardar resultados
        if save_region:
            self._save_detection_visualization(img, signature_region, ine_image_path)
            self._save_extracted_signature(signature_processed, ine_image_path, signature_region)
        
        return signature_processed
    
    def _preprocess_signature(self, roi):
        """Procesa la región de la firma"""
        if len(roi.shape) == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi.copy()
        
        # Mejorar contraste
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Binarizar
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return binary
    
    def _save_detection_visualization(self, img, region, original_path):
        """Guarda visualización"""
        vis = img.copy()
        x, y, w, h = region
        cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 255, 0), 3)
        cv2.putText(vis, "FIRMA DETECTADA", (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        base = os.path.basename(original_path)
        name = os.path.splitext(base)[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        out_path = os.path.join(self.output_dir, f"detection_{name}_{timestamp}.jpg")
        cv2.imwrite(out_path, vis)
        print(f"📸 Visualización: {out_path}")
    
    def _save_extracted_signature(self, signature, original_path, region):
        """Guarda la firma"""
        base = os.path.basename(original_path)
        name = os.path.splitext(base)[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        out_path = os.path.join(self.output_dir, f"signature_{name}_{timestamp}.png")
        cv2.imwrite(out_path, signature)
        print(f"✍️ Firma guardada: {out_path}")
