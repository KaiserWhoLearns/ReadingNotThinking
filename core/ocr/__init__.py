# core/ocr/__init__.py
from .base import BaseOCRProcessor, OCRResult
from .ocr_v2 import OCRProcessorV2
from .ocr_v3 import OCRProcessorV3 

OCR_REGISTRY = {
    'ocr_v2': OCRProcessorV2,  
    'ocr_v3': OCRProcessorV3,  
}

def get_ocr_processor(mode: str, **kwargs):
    """Get OCR processor by mode"""
    if mode not in OCR_REGISTRY:
        raise ValueError(f"Unknown OCR mode: {mode}. Available: {list(OCR_REGISTRY.keys())}")
    return OCR_REGISTRY[mode](**kwargs)