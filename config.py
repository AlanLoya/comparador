class Config:
    # Configuraciones de procesamiento de imágenes
    IMAGE_FORMATS = ['.png', '.jpg', '.jpeg', '.jfif']
    THRESHOLD_VALUE = 127
    MAX_IMAGE_SIZE = (800, 800)
    
    # Configuraciones de extracción de firma INE - VERSIÓN MEJORADA
    INE_SIGNATURE_REGION = {
        'position_1': {  # Junto al nombre (MÁS COMÚN)
            'x_ratio': 0.35,
            'y_ratio': 0.45,
            'width_ratio': 0.25,
            'height_ratio': 0.08,
            'priority': 1  # Mayor prioridad
        },
        'position_2': {  # Junto al domicilio
            'x_ratio': 0.55,
            'y_ratio': 0.60,
            'width_ratio': 0.25,
            'height_ratio': 0.08,
            'priority': 2
        }
    }
    
    # Umbrales de detección
    SIGNATURE_DETECTION_THRESHOLD = 0.3
    EDGE_DENSITY_THRESHOLD = 0.05
    
    # Umbral de similitud
    MIN_SIMILARITY_THRESHOLD = 0.6