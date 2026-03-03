# main.py
import os
import sys
import argparse
import traceback

from models.signature_matcher import SignatureMatcher
from utils.image_processor import ImageProcessor

def print_banner():
    """Imprime banner del programa"""
    banner = """
    ╔══════════════════════════════════════════════╗
    ║        COMPARADOR DE FIRMAS - INE            ║
    ║        Validación de Firmas v1.0             ║
    ╚══════════════════════════════════════════════╝
    """
    print(banner)

def validate_paths(signature_path, ine_path):
    """Valida que los archivos existan"""
    if not os.path.exists(signature_path):
        print(f"Error: No se encuentra la firma en: {signature_path}")
        return False
    
    if not os.path.exists(ine_path):
        print(f"Error: No se encuentra el INE en: {ine_path}")
        return False
    
    return True

def print_result(result):
    """Imprime el resultado de la comparación"""
    print("\n" + "═"*50)
    print("📊 RESULTADO DE LA COMPARACIÓN")
    print("═"*50)
    
    if not result['success']:
        print(f"Error: {result.get('error', 'Error desconocido')}")
        return
    
    # Score principal
    print(f"\nSIMILITUD GLOBAL: {result['similarity_percentage']:.2f}%")
    print(f"📝 {result['message']}")
    
    # Scores detallados
    print("\nANÁLISIS DETALLADO:")
    for method, score in result['detailed_scores'].items():
        method_names = {
            'ssim': 'Estructural (SSIM)',
            'sift': 'Características SIFT',
            'orb': 'Características ORB',
            'histogram': 'Histogramas',
            'contour': 'Contornos'
        }
        print(f"  • {method_names.get(method, method)}: {score}")
    
    # Conclusión
    print("\n" + "═"*50)
    if result['is_match']:
        print("✅ CONCLUSIÓN: Las firmas COINCIDEN")
    else:
        print("CONCLUSIÓN: Las firmas NO COINCIDEN")
    print("═"*50)

def main():
    # parser = argparse.ArgumentParser(
    #     description='Comparador de Firmas - INE México',
    #     formatter_class=argparse.RawDescriptionHelpFormatter,
    #     epilog="""
    #         Ejemplos de uso:
    #         python main.py --firma firma.png --ine ine.jpg
    #         python main.py -f ./firmas/mi_firma.png -i ./documentos/ine.jpeg
    #                 """
    #     )
    
    # parser.add_argument(
    #     '-f', '--firma',
    #     required=True,
    #     help='Ruta de la imagen de la firma a comparar'
    # )
    
    # parser.add_argument(
    #     '-i', '--ine',
    #     required=True,
    #     help='Ruta de la imagen del INE que contiene la firma'
    # )
    
    # parser.add_argument(
    #     '-v', '--verbose',
    #     action='store_true',
    #     help='Muestra información detallada del proceso'
    # )
    
    # args = parser.parse_args()
    
    path_signature = os.path.join(os.getcwd(), 'assets', 'FIRMA.png')
    path_ine = os.path.join(os.getcwd(), 'assets', 'INE.jpg')

    # Mostrar banner
    print_banner()
    
    # Validar archivos
    print(f"📂 Firma: {path_signature}")
    print(f"📂 INE: {path_ine}")
    
    if not validate_paths(path_signature, path_ine):
        sys.exit(1)
    
    try:
        # Crear matcher y ejecutar comparación
        matcher = SignatureMatcher()
        
        print("\n🔧 Modo verbose activado - Procesando...\n")
        
        result = matcher.match_signatures(path_signature, path_ine)
        
        # Mostrar resultado
        print_result(result)
        
        # Código de salida
        if result['success'] and result['is_match']:
            sys.exit(0)  # Coinciden
        else:
            sys.exit(1)  # No coinciden o error
            
    except KeyboardInterrupt:
        print("\n\n⚠️ Proceso interrumpido por el usuario")
        sys.exit(130)
    except Exception as e:
        print(f"\nError inesperado: {str(e)}")
        print(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    main()