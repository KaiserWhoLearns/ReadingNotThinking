"""
Qwen model implementation
"""
import torch
from typing import Optional, Any, Dict
from PIL import Image
from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor
)

from .base_model import BaseVLMModel, ModelConfig


class QwenModel(BaseVLMModel):
    """Qwen model implementation (supports Qwen2-VL and Qwen2.5-VL, 7B and 32B versions)"""

    def __init__(self, config: ModelConfig):
        super().__init__(config)

    def load_model(self):
        """Load Qwen model and processor"""
        print(f"Loading Qwen model: {self.config.model_name}...")

        # Determine which model class to use based on model name
        if 'Qwen2.5-VL' in self.config.model_name:
            # Qwen2.5-VL models
            model_class = Qwen2_5_VLForConditionalGeneration
            print("Using Qwen2.5-VL model class")
        elif 'Qwen2-VL' in self.config.model_name:
            # Qwen2-VL (original) models
            model_class = Qwen2VLForConditionalGeneration
            print("Using Qwen2-VL model class")
        else:
            # Default to Qwen2.5-VL for backward compatibility
            model_class = Qwen2_5_VLForConditionalGeneration
            print("Using default Qwen2.5-VL model class")

        # Load model with specific configurations
        self.model = model_class.from_pretrained(
            self.config.model_name,
            torch_dtype=self.config.dtype,
            attn_implementation=self.config.additional_args.get(
                'attn_implementation',
                'sdpa'
            ),
            device_map="auto" if self.config.device == 'cuda' else None,
            cache_dir=self.config.cache_dir
        )
        
        # Load processor with use_fast=False to maintain compatibility
        # and avoid the breaking change warning about fast vs slow processor
        self.processor = AutoProcessor.from_pretrained(
            self.config.model_name,
            cache_dir=self.config.cache_dir,
            use_fast=False
        )
        
        print("Qwen model loaded successfully")
    
    def preprocess_input(
        self,
        text: Optional[str] = None,
        image: Optional[Any] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Preprocess inputs for Qwen model"""
        conversation = []
        
        if image is not None and text is not None:
            # Mixed mode: both text and image
            conversation.append({
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": text}
                ]
            })
        elif image is not None:
            # Image only mode
            conversation.append({
                "role": "user",
                "content": [
                    {"type": "image", "image": image}
                ]
            })
        else:
            # Text only mode
            conversation.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": text}
                ]
            })
        
        return {"conversation": conversation}
    
    def generate(
        self,
        text: Optional[str] = None,
        image: Optional[Any] = None,
        max_new_tokens: int = 512,
        **kwargs
    ) -> str:
        """Generate response using Qwen model"""
        try:
            inputs = self.preprocess_input(text, image)
            
            # Apply chat template and prepare inputs
            text_prompt = self.processor.apply_chat_template(
                inputs["conversation"],
                tokenize=False,
                add_generation_prompt=True
            )
            
            if image is not None:
                # Process with image
                if isinstance(image, str):
                    # Load image from path
                    image = Image.open(image)
                
                model_inputs = self.processor(
                    text=[text_prompt],
                    images=[image],
                    return_tensors="pt"
                )
            else:
                # Process text only
                model_inputs = self.processor(
                    text=[text_prompt],
                    return_tensors="pt"
                )
            
            # Move to device
            if self.config.device == 'cuda':
                model_inputs = model_inputs.to(self.config.device)
            
            # Generate
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **model_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=kwargs.get('temperature', 0.0),
                    top_p=kwargs.get('top_p', 1.0)
                )
            
            # Extract generated tokens
            generated_ids = [
                output_ids[len(input_ids):]
                for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
            ]
            
            # Decode response
            response = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]
            
            return response.strip()
            
        except Exception as e:
            print(f"Error during generation: {e}")
            return None