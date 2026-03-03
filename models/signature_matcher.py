import cv2
import numpy as np
import os
from utils.signature_extractor import SignatureExtractor
from utils.signature_comparator import SignatureComparator
from utils.image_processor import ImageProcessor

class SignatureMatcher:
    def __init__(self, save_extracted=True, output_dir="extracted_signatures"):
        self.extractor = SignatureExtractor(save_extracted, output_dir)
        self.comparator = SignatureComparator()
        self.processor = ImageProcessor()
        self.output_dir = output_dir
        
        # Crear subdirectorios para diferentes tipos de salida
        if save_extracted:
            self.comparison_dir = os.path.join(output_dir, "comparisons")
            os.makedirs(self.comparison_dir, exist_ok=True)
    
    def match_signatures(self, signature_path, ine_path, save_comparison=True):
        """
        Compara una firma de imagen con la firma extraída de un INE
        Ahora guarda imágenes de la comparación
        """
        try:
            # Cargar y procesar firma de entrada
            print("📸 Procesando firma de entrada...")
            signature_img = self.processor.load_image(signature_path)
            signature_processed = self.processor.preprocess_signature(signature_img)
            
            # Extraer firma del INE (esto ya guarda automáticamente la región)
            print("🆔 Extrayendo firma del INE...")
            ine_signature = self.extractor.extract_from_ine(ine_path, save_region=True)
            
            # Comparar firmas
            print("🔍 Comparando firmas...")
            comparison_result = self.comparator.compare_signatures(
                signature_processed, 
                ine_signature
            )
            
            # Guardar visualización de la comparación
            if save_comparison:
                self._save_comparison_visualization(
                    signature_processed, 
                    ine_signature, 
                    signature_path, 
                    ine_path, 
                    comparison_result
                )
            
            # Generar resultado
            result = {
                'success': True,
                'similarity_score': comparison_result['final_score'],
                'similarity_percentage': comparison_result['final_score'] * 100,
                'is_match': comparison_result['is_similar'],
                'detailed_scores': {
                    k: f"{v*100:.2f}%" 
                    for k, v in comparison_result['detailed_scores'].items()
                },
                'message': self._get_result_message(comparison_result['final_score']),
                'extraction_info': {
                    'output_directory': self.output_dir,
                    'signatures_saved': True
                }
            }
            
            return result
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'similarity_score': 0,
                'is_match': False
            }
    
    def _save_comparison_visualization(self, sig1, sig2, sig1_path, sig2_path, result):
        """
        Guarda una visualización de la comparación de firmas
        """
        # Crear una imagen combinada para visualización
        h1, w1 = sig1.shape[:2]
        h2, w2 = sig2.shape[:2]
        
        # Altura máxima para la combinación
        max_height = max(h1, h2)
        total_width = w1 + w2 + 50  # 50 píxeles de separación
        
        # Crear lienzo blanco
        canvas = np.ones((max_height + 100, total_width, 3), dtype=np.uint8) * 255
        
        # Convertir firmas a BGR para color
        sig1_color = cv2.cvtColor(sig1, cv2.COLOR_GRAY2BGR)
        sig2_color = cv2.cvtColor(sig2, cv2.COLOR_GRAY2BGR)
        
        # Colocar firmas en el canvas
        canvas[50:50+h1, 25:25+w1] = sig1_color
        canvas[50:50+h2, 25+w1+25:25+w1+25+w2] = sig2_color
        
        # Añadir etiquetas
        cv2.putText(canvas, "Firma Original", (25, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(canvas, "Firma INE", (25+w1+25, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        # Añadir resultado
        score_text = f"Similitud: {result['final_score']*100:.2f}%"
        color = (0, 255, 0) if result['is_similar'] else (0, 0, 255)
        cv2.putText(canvas, score_text, (25, max_height + 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # Añadir conclusión
        conclusion = "COINCIDEN" if result['is_similar'] else "NO COINCIDEN"
        cv2.putText(canvas, f"CONCLUSION: {conclusion}", (25, max_height + 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Guardar imagen
        import os
        from datetime import datetime
        
        base_name1 = os.path.basename(sig1_path)
        base_name2 = os.path.basename(sig2_path)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        output_path = os.path.join(self.comparison_dir, 
                                   f"comparison_{timestamp}_{base_name1}_vs_{base_name2}.jpg")
        cv2.imwrite(output_path, canvas)
        print(f"🖼️ Visualización de comparación guardada: {output_path}")
        
        # También guardar los scores detallados en un archivo de texto
        scores_path = os.path.join(self.comparison_dir, 
                                  f"scores_{timestamp}.txt")
        with open(scores_path, 'w') as f:
            f.write("=== RESULTADOS DETALLADOS DE COMPARACIÓN ===\n\n")
            f.write(f"Fecha: {timestamp}\n")
            f.write(f"Firma original: {base_name1}\n")
            f.write(f"Firma INE: {base_name2}\n\n")
            f.write(f"SCORE GLOBAL: {result['final_score']*100:.2f}%\n")
            f.write(f"CONCLUSIÓN: {conclusion}\n\n")
            f.write("SCORES POR MÉTODO:\n")
            for method, score in result['detailed_scores'].items():
                method_names = {
                    'ssim': 'Estructural (SSIM)',
                    'sift': 'Características SIFT',
                    'orb': 'Características ORB',
                    'histogram': 'Histogramas',
                    'contour': 'Contornos'
                }
                f.write(f"  • {method_names.get(method, method)}: {score}\n")
    
    def _get_result_message(self, score):
        """Genera mensaje descriptivo basado en el score"""
        if score >= 0.85:
            return "✅ FIRMAS MUY SIMILARES - Alta probabilidad de coincidencia"
        elif score >= 0.70:
            return "⚠️ FIRMAS SIMILARES - Probable coincidencia"
        elif score >= 0.60:
            return "⚠️ FIRMAS PARCIALMENTE SIMILARES - Revisión manual recomendada"
        else:
            return "❌ FIRMAS DIFERENTES - Baja probabilidad de coincidencia"