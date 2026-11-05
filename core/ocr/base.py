# core/ocr/base.py
from dataclasses import dataclass
from typing import Optional, Dict, Any, List

@dataclass
class OCRResult:
    """OCR processing result"""
    success: bool
    extracted_text: Optional[str] = None
    confidence: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

class BaseOCRProcessor:
    """Base OCR processor class"""
    
    def __init__(self, confidence: float = 0.5, **kwargs):
        self.confidence = confidence
        self.config = kwargs
    
    def process(
        self,
        image_path: str,
        question: str = None,
        choices: List[str] = None
    ) -> OCRResult:
        """Process image and return OCR result"""
        raise NotImplementedError

    def build_prompt(
        self,
        ocr_result: OCRResult,
        question: str,
        choices: List[str] = None
    ) -> str:
        """Build prompt based on OCR result"""
        raise NotImplementedError