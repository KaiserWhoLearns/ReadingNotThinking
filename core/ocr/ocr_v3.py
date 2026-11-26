# core/ocr/ocr_v3.py
"""
OCR V3: End-to-end visual reasoning
Features: Image directly participates in reasoning, model completes OCR+reasoning in one step
"""
import logging
from typing import List, Optional
from PIL import Image
import torch

from .base import BaseOCRProcessor, OCRResult


class OCRProcessorV3(BaseOCRProcessor):
    """
    OCR V3 processor - End-to-end reasoning

    Workflow:
    Image + "Extract via OCR and answer" → VLM → Answer

    Differences from V2:
    - V2: Image → Text → Answer (two steps)
    - V3: Image → Answer (one step, image participates throughout)

    Advantages:
    - Faster (only one inference)
    - No image information loss (no intermediate text representation)
    - Model can see image and understand question simultaneously

    Disadvantages:
    - Cannot view extracted text (difficult to debug)
    """
    
    def __init__(self, confidence: float = 0.5, **kwargs):
        super().__init__(confidence=confidence, **kwargs)

        # V3 can work with either raw model/processor OR wrapped VLM model
        self.raw_model = kwargs.get('model')
        self.raw_processor = kwargs.get('processor')
        self.vlm_model = kwargs.get('vlm_model')  # Wrapped model with generate() method
        self.dataset_type = kwargs.get('dataset_type')  # Dataset type for custom prompts

        # Use raw model if available (Qwen), otherwise use wrapped VLM model (InternLM, Pixtral, GPT-5)
        self.use_raw_model = (self.raw_model is not None and self.raw_processor is not None)

        if not self.use_raw_model and not self.vlm_model:
            raise ValueError("OCR V3 requires either 'model'+'processor' or 'vlm_model' in kwargs")

        # V3 system prompt (guide model to do OCR+reasoning)
        # Combines OCR extraction instruction with reasoning instruction
        if self.dataset_type == 'mathvista':
            # MathVista-specific system prompt (handles both multiple-choice and free-form)
            self.system_prompt = kwargs.get(
                'system_prompt',
                "You are an Optical Character Recognition (OCR) model and an expert at solving mathematical problems. "
                "Your task involves two steps:\n"
                "1. Extract all readable text from the provided image, including the question, diagrams, equations, and any other content.\n"
                "2. Then solve the problem based on the extracted content.\n\n"
                "OCR Instructions:\n"
                "- Identify and transcribe all visible text exactly as it appears, including numbers, punctuation, and symbols.\n"
                "- Preserve line breaks and spacing whenever possible.\n"
                "- For mathematical content (equations, diagrams, tables), format using clear text notation.\n"
                "- If a word or section is unclear, write [illegible] in its place.\n"
                "- Do not interpret, summarize, or translate the text—transcribe it exactly as shown."
            )

            # MathVista user prompt (works for both question types)
            self.user_prompt = kwargs.get(
                'user_prompt',
                "Please first extract all text from this image using your OCR capability, "
                "then solve the problem based on the extracted content. "
                "Enclose only the final answer within <answer> and </answer>. "
                "Do not include any additional text inside the tags."
            )
        else:
            # Default MMLU-style system prompt (multiple-choice)
            self.system_prompt = kwargs.get(
                'system_prompt',
                "You are an Optical Character Recognition (OCR) model and an expert at solving multiple choice questions. "
                "Your task involves two steps:\n"
                "1. Extract all readable text from the provided image, including the question, options, and any other content.\n"
                "2. Then treat the extracted content as a textual problem and solve it.\n\n"
                "OCR Instructions:\n"
                "- Identify and transcribe all visible text exactly as it appears, including numbers, punctuation, and symbols.\n"
                "- Preserve line breaks and spacing whenever possible.\n"
                "- For structured content (tables, forms, equations, lists), format using simple text notation.\n"
                "- If a word or section is unclear, write [illegible] in its place.\n"
                "- Do not interpret, summarize, or translate the text—transcribe it exactly as shown."
            )

            # Default user prompt (MMLU-style multiple-choice)
            self.user_prompt = kwargs.get(
                'user_prompt',
                "Please first extract all text from this image using your OCR capability, "
                "then answer the multiple-choice question based on the extracted content. "
                "Provide your final answer choice (A, B, C, or D) in curly braces {{}}."
            )

        self.max_tokens = kwargs.get('max_tokens', 10000)  # Large limit to avoid truncation
    
    def process(self, image_path: str, question: str = None,
                choices: List[str] = None) -> OCRResult:
        """
        End-to-end processing: Image input directly, model outputs answer

        Note: V3 does not extract text, but returns model response directly
        """
        try:
            # Load image
            logging.info(f"[OCR V3] Loading image from: {image_path}")
            image = Image.open(image_path).convert('RGB')
            logging.info(f"[OCR V3] Image loaded successfully, size: {image.size}")

            if self.use_raw_model:
                # Use raw Transformers model (Qwen-style)
                logging.info(f"[OCR V3] Using raw Transformers model for end-to-end processing")
                # Build messages (key: image placeholder)
                messages = [
                    {
                        "role": "system",
                        "content": self.system_prompt
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},  # Image placeholder
                            {"type": "text", "text": self.user_prompt}
                        ]
                    }
                ]

                # Apply chat template
                text = self.raw_processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )

                # Process inputs (image + text together)
                inputs = self.raw_processor(
                    text=text,
                    images=[image],
                    return_tensors="pt"
                ).to(self.raw_model.device)

                # Generate answer
                logging.info(f"[OCR V3] Generating end-to-end response (max_tokens={self.max_tokens})...")
                with torch.no_grad():
                    outputs = self.raw_model.generate(
                        **inputs,
                        max_new_tokens=self.max_tokens,
                        do_sample=False  # Deterministic output
                    )

                # Decode
                generated_ids = outputs[0][inputs.input_ids.shape[1]:]
                response = self.raw_processor.decode(
                    generated_ids,
                    skip_special_tokens=True
                ).strip()
                logging.info(f"[OCR V3] End-to-end processing complete. Response length: {len(response)} characters")

                # Clean up memory
                torch.cuda.empty_cache()

            else:
                # Use wrapped VLM model (InternLM, Pixtral, GPT-5)
                logging.info(f"[OCR V3] Using wrapped VLM model for end-to-end processing: {type(self.vlm_model).__name__}")
                # Build simple text prompt (VLM model handles formatting internally)
                text_prompt = f"{self.system_prompt}\n\n{self.user_prompt}"

                # Use model's generate method
                logging.info(f"[OCR V3] Generating end-to-end response (max_tokens={self.max_tokens})...")
                response = self.vlm_model.generate(
                    text=text_prompt,
                    image=image,
                    max_new_tokens=self.max_tokens,
                    temperature=0.0
                )

                if not response:
                    response = ""
                    logging.warning(f"[OCR V3] Model returned empty response")
                else:
                    logging.info(f"[OCR V3] End-to-end processing complete. Response length: {len(response)} characters")

            # For GPT-5, allow empty responses without raising error
            is_gpt5 = (not self.use_raw_model and
                      self.vlm_model is not None and
                      type(self.vlm_model).__name__ == 'GPT5Model')

            if not response and not is_gpt5:
                raise ValueError("Model returned empty response")

            # V3 special: no "extracted text" concept, directly stores answer
            return OCRResult(
                success=True,
                extracted_text=None,  # V3 does not extract text
                confidence=1.0,
                metadata={
                    'method': 'end_to_end_v3',
                    'model_response': response,  # Store answer directly (empty if GPT-5 failed)
                    'one_step': True
                }
            )
        
        except Exception as e:
            logging.error(f"OCR V3 end-to-end processing failed: {e}")
            raise
    
    def build_prompt(self, ocr_result: OCRResult, question: str,
                     choices: List[str] = None) -> str:
        """
        V3 does not need to build prompt, as it's completed in process

        This method returns the model's direct response
        """
        # V3's "prompt" is actually the model's response
        return ocr_result.metadata.get('model_response', '')