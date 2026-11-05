"""
Base model loader class for Vision-Language Models
"""
import torch
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, Union, List
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Configuration for model loading"""
    model_name: str
    device: str = 'cuda'
    dtype: torch.dtype = torch.bfloat16
    max_length: int = 2048
    cache_dir: Optional[str] = None
    additional_args: Dict[str, Any] = None

    def __post_init__(self):
        if self.additional_args is None:
            self.additional_args = {}


class BaseVLMModel(ABC):
    """Base class for Vision-Language Models"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None
        self.processor = None
        self.tokenizer = None
        self._check_device()
        
    def _check_device(self):
        """Check and set appropriate device"""
        if self.config.device == 'cuda' and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.config.device = 'cpu'
            self.config.dtype = torch.float32
    
    @abstractmethod
    def load_model(self):
        """Load the model and processor/tokenizer"""
        pass
    
    @abstractmethod
    def generate(
        self, 
        text: Optional[str] = None, 
        image: Optional[Any] = None,
        max_new_tokens: int = 512,
        **kwargs
    ) -> str:
        """Generate response from text and/or image input"""
        pass
    
    @abstractmethod
    def preprocess_input(
        self,
        text: Optional[str] = None,
        image: Optional[Any] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Preprocess inputs for the model"""
        pass
    
    def supports_ocr(self) -> bool:
        """Check if this model supports OCR modes (V2/V3)

        Returns:
            True if model has both underlying model and processor for OCR, False otherwise
        """
        return hasattr(self, 'model') and self.model is not None and \
               hasattr(self, 'processor') and self.processor is not None

    def get_ocr_components(self) -> Tuple[Any, Any]:
        """Get the underlying model and processor for OCR processing

        Returns:
            Tuple of (model, processor) for OCR modes, or (None, None) if not supported
        """
        if self.supports_ocr():
            return self.model, self.processor
        return None, None

    def extract_answer(self, response: str, choices: Optional[List[str]] = None) -> Optional[str]:
        """Extract answer from model response (common for MMLU)

        Args:
            response: Model's text response
            choices: Optional list of answer choices. If provided, will check if the content
                    within <answer> tags contains the text of an option and map it to the
                    corresponding letter.

        Returns:
            Extracted answer letter (A/B/C/D) or None
        """
        import re

        # First, check for answers enclosed in <answer> tags
        answer_match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL | re.IGNORECASE)
        if answer_match:
            extracted = answer_match.group(1).strip()
            extracted_upper = extracted.upper()

            # If it's a single letter A-D, return it
            if len(extracted_upper) == 1 and extracted_upper in 'ABCD':
                return extracted_upper

            # If it contains a letter option, extract it
            letter_match = re.search(r'\b([ABCD])\b', extracted_upper)
            if letter_match:
                return letter_match.group(1)

            # NEW: Check if the extracted text matches one of the option texts
            if choices and len(choices) >= 4:
                for idx, choice in enumerate(choices[:4]):  # Only check A, B, C, D
                    choice_text = choice.strip()
                    if not choice_text:
                        continue

                    # Check if extracted answer matches this choice (case-insensitive)
                    if extracted.strip().lower() == choice_text.lower():
                        # Map index to letter: 0->A, 1->B, 2->C, 3->D
                        return chr(ord('A') + idx)

        response = response.strip().upper()

        # Common patterns for answer extraction
        patterns = [
            r'ANSWER[:\s]*([ABCD])',
            r'THE ANSWER IS[:\s]*([ABCD])',
            r'CORRECT ANSWER[:\s]*([ABCD])',
            r'^([ABCD])\.?\s*$',
            r'\b([ABCD])\b(?=\s*$|\.|\))',
        ]

        for pattern in patterns:
            match = re.search(pattern, response)
            if match:
                return match.group(1)

        # Fallback methods
        option_pattern = r'\b([ABCD])[\.\)]'
        matches = re.findall(option_pattern, response)
        if matches:
            return matches[-1]

        letter_matches = re.findall(r'\b([ABCD])\b', response)
        if letter_matches:
            if len(set(letter_matches)) == 1:
                return letter_matches[0]
            return letter_matches[-1]

        return None
    
    def batch_generate(
        self,
        inputs: List[Dict[str, Any]],
        max_new_tokens: int = 512,
        batch_size: int = 1,
        **kwargs
    ) -> List[str]:
        """Batch generation for multiple inputs"""
        results = []
        
        for i in range(0, len(inputs), batch_size):
            batch = inputs[i:i + batch_size]
            batch_results = []
            
            for item in batch:
                response = self.generate(
                    text=item.get('text'),
                    image=item.get('image'),
                    max_new_tokens=max_new_tokens,
                    **kwargs
                )
                batch_results.append(response)
            
            results.extend(batch_results)
        
        return results