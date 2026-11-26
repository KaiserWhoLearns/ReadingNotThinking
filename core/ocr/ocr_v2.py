# core/ocr/ocr_v2.py
"""
OCR V2: Model-driven two-step approach
Features:
1. Use VLM model itself for OCR extraction (instead of EasyOCR)
2. Then use the same model to reason over extracted text
3. Advantage: Model understands its own extracted content, context is coherent
"""
import logging
from typing import List, Optional
from PIL import Image
import torch

from .base import BaseOCRProcessor, OCRResult


class OCRProcessorV2(BaseOCRProcessor):
    """
    OCR V2 processor - Model-based bootstrapped OCR

    Workflow:
    1. Image → VLM (OCR mode) → Extracted text
    2. Extracted text → VLM (reasoning mode) → Answer

    Advantages:
    - Model understands its own extracted content
    - Can preserve structural information (formulas, tables, etc.)
    - No dependency on external OCR tools

    Disadvantages:
    - Requires two model calls, slower
    - High requirements on model capability
    """
    
    def __init__(self, confidence: float = 0.5, **kwargs):
        super().__init__(confidence=confidence, **kwargs)

        # V2 can work with either raw model/processor OR wrapped VLM model
        self.raw_model = kwargs.get('model')
        self.raw_processor = kwargs.get('processor')
        self.vlm_model = kwargs.get('vlm_model')  # Wrapped model with generate() method
        self.dataset_type = kwargs.get('dataset_type')  # Dataset type for custom prompts

        # Use raw model if available (Qwen), otherwise use wrapped VLM model (InternLM, Pixtral, GPT-5)
        self.use_raw_model = (self.raw_model is not None and self.raw_processor is not None)

        if not self.use_raw_model and not self.vlm_model:
            raise ValueError("OCR V2 requires either 'model'+'processor' or 'vlm_model' in kwargs")

        # OCR prompt configuration
        self.ocr_system_prompt = kwargs.get(
            'ocr_system_prompt',
            "You are an Optical Character Recognition (OCR) model. Your task is to extract all readable text from the provided image.\n\n"
            "Instructions:\n"
            "1. Identify and transcribe all visible text exactly as it appears, including numbers, punctuation, and symbols.\n"
            "2. Preserve line breaks and spacing whenever possible.\n"
            "3. For structured content (tables, forms, equations, lists), format using simple text notation:\n"
            "   - Tables: use tabs or | separators between columns\n"
            "   - Lists: use bullet points (-) or numbers\n"
            "   - Equations: reproduce mathematical symbols faithfully\n"
            "4. If a word or section is unclear, write [illegible] in its place.\n"
            "5. Do not interpret, summarize, or translate the text—transcribe it exactly as shown."
        )
        
        self.ocr_max_tokens = kwargs.get('ocr_max_tokens', 10000)  # Large limit to avoid truncation
    
    def process(self, image_path: str, question: str = None,
                choices: List[str] = None) -> OCRResult:
        """
        Use model for OCR extraction

        Args:
            image_path: Path to image
            question: Original question (not used in V2, extracted from image)
            choices: Choice list (not used in V2)

        Returns:
            OCRResult containing model-extracted text
        """
        try:
            # Load image
            logging.info(f"[OCR V2] Loading image from: {image_path}")
            image = Image.open(image_path).convert('RGB')
            logging.info(f"[OCR V2] Image loaded successfully, size: {image.size}")

            if self.use_raw_model:
                # Use raw Transformers model (Qwen-style)
                logging.info(f"[OCR V2] Using raw Transformers model for OCR extraction")
                # Build OCR extraction messages (with image placeholder)
                ocr_messages = [
                    {"role": "system", "content": self.ocr_system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},  # Image placeholder
                            {"type": "text", "text": "Please extract all text from this image:"}
                        ]
                    }
                ]

                # Apply chat template
                text_prompt = self.raw_processor.apply_chat_template(
                    ocr_messages,
                    tokenize=False,
                    add_generation_prompt=True
                )

                # Process inputs (with image)
                inputs = self.raw_processor(
                    text=text_prompt,
                    images=[image],
                    return_tensors="pt"
                ).to(self.raw_model.device)

                # Generate OCR result
                logging.info(f"[OCR V2] Generating OCR extraction (max_tokens={self.ocr_max_tokens})...")
                with torch.no_grad():
                    outputs = self.raw_model.generate(
                        **inputs,
                        max_new_tokens=self.ocr_max_tokens,
                        temperature=0.1  # Low temperature for stable output
                    )

                # Decode
                generated_ids = outputs[0][inputs.input_ids.shape[1]:]
                extracted_text = self.raw_processor.decode(
                    generated_ids,
                    skip_special_tokens=True
                ).strip()
                logging.info(f"[OCR V2] OCR extraction complete. Extracted {len(extracted_text)} characters")

                # Clean up memory
                torch.cuda.empty_cache()

            else:
                # Use wrapped VLM model (InternLM, Pixtral, GPT-5)
                logging.info(f"[OCR V2] Using wrapped VLM model for OCR extraction: {type(self.vlm_model).__name__}")
                # Build simple text prompt (VLM model handles formatting internally)
                text_prompt = f"{self.ocr_system_prompt}\n\nPlease extract all text from this image:"

                # Use model's generate method
                logging.info(f"[OCR V2] Generating OCR extraction (max_tokens={self.ocr_max_tokens})...")
                extracted_text = self.vlm_model.generate(
                    text=text_prompt,
                    image=image,
                    max_new_tokens=self.ocr_max_tokens,
                    temperature=0.1
                )

                if not extracted_text:
                    extracted_text = ""
                    logging.warning(f"[OCR V2] Model returned empty OCR extraction")
                else:
                    logging.info(f"[OCR V2] OCR extraction complete. Extracted {len(extracted_text)} characters")

            # For GPT-5, allow empty responses without raising error
            is_gpt5 = (not self.use_raw_model and
                      self.vlm_model is not None and
                      type(self.vlm_model).__name__ == 'GPT5Model')

            if not extracted_text and not is_gpt5:
                raise ValueError("Model returned empty OCR result")

            return OCRResult(
                success=True,
                extracted_text=extracted_text,  # Empty if GPT-5 failed
                confidence=1.0,  # Model-based OCR has no confidence concept
                metadata={
                    'method': 'model_based_ocr_v2',
                    'model': 'vlm_self',
                    'max_tokens': self.ocr_max_tokens
                }
            )

        except Exception as e:
            logging.error(f"OCR V2 model extraction failed: {e}")
            raise
    
    def build_prompt(self, ocr_result: OCRResult, question: str,
                     choices: List[str] = None) -> str:
        """Build second-step reasoning prompt using text mode format"""
        if self.dataset_type in ['mathvista', 'gsm8k', 'gsm8kfewcot', 'humaneval']:
            # MathVista/GSM8K/HumanEval: Not all questions are multiple choice
            prompt = f"""Solve the following problem based on the extracted text.

{ocr_result.extracted_text}

Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."""
        else:
            # MMLU/ARC: All questions are multiple choice
            prompt = f"""Answer the following multiple choice question. Respond with just the letter of the correct answer (A, B, C, or D).

{ocr_result.extracted_text}

Answer:"""
        return prompt