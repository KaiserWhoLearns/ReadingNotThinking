"""
Pixtral model implementation using vLLM
"""
import os
import torch
import base64
from typing import Optional, Any, Dict, List
from PIL import Image
from io import BytesIO
from vllm import LLM
from vllm.sampling_params import SamplingParams

from .base_model import BaseVLMModel, ModelConfig


class PixtralModel(BaseVLMModel):
    """Pixtral/Mistral model implementation using vLLM"""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.sampling_params = None
        
    def load_model(self):
        """Load Pixtral model using vLLM"""
        print(f"Loading Pixtral model: {self.config.model_name}...")
        
        # Set environment variables for vLLM
        os.environ['VLLM_ALLOW_UNSAFE_CODE'] = '1'
        os.environ['VLLM_ALLOW_UNSAFE_REQUEST'] = '1'
        
        # Configure vLLM
        max_model_len = self.config.additional_args.get('max_model_len', 8192)
        tensor_parallel_size = self.config.additional_args.get('tensor_parallel_size', 1)
        
        try:
            # Try with allowed_local_media_path parameter
            self.model = LLM(
                model=self.config.model_name,
                tokenizer_mode="mistral",
                max_model_len=max_model_len,
                tensor_parallel_size=tensor_parallel_size,
                allowed_local_media_path=self.config.additional_args.get(
                    'allowed_local_media_path',
                    os.getcwd()
                )
            )
        except TypeError:
            # Fallback without the parameter
            print("Warning: allowed_local_media_path not supported, trying without it...")
            self.model = LLM(
                model=self.config.model_name,
                tokenizer_mode="mistral",
                max_model_len=max_model_len,
                tensor_parallel_size=tensor_parallel_size
            )
        
        # Set default sampling parameters
        self.sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=512,
            stop=["</s>", "[/INST]"]
        )
        
        print("Pixtral model loaded successfully")
    
    def encode_image_to_base64(self, image_path: str) -> str:
        """Encode image to base64 string"""
        with open(image_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')
    
    def preprocess_input(
        self,
        text: Optional[str] = None,
        image: Optional[Any] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Preprocess inputs for Pixtral model"""
        messages = []
        
        if image is not None:
            # Handle image input
            if isinstance(image, str):
                # Image path provided
                image_base64 = self.encode_image_to_base64(image)
            elif isinstance(image, Image.Image):
                # PIL Image provided
                buffered = BytesIO()
                image.save(buffered, format="PNG")
                image_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
            else:
                raise ValueError(f"Unsupported image type: {type(image)}")
            
            # Create message with image
            content = []

            # Add image content
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image_base64}"}
            })

            # Add text if provided
            if text:
                content.append({"type": "text", "text": text})

            messages.append({
                "role": "user",
                "content": content
            })
        else:
            # Text only
            messages.append({
                "role": "user",
                "content": text
            })
        
        return {"messages": messages}
    
    def generate(
        self,
        text: Optional[str] = None,
        image: Optional[Any] = None,
        max_new_tokens: int = 512,
        **kwargs
    ) -> str:
        """Generate response using Pixtral model"""
        try:
            inputs = self.preprocess_input(text, image)
            
            # Update sampling parameters if needed
            sampling_params = SamplingParams(
                temperature=kwargs.get('temperature', 0.0),
                max_tokens=max_new_tokens,
                stop=kwargs.get('stop', ["</s>", "[/INST]"])
            )
            
            # Generate using vLLM
            outputs = self.model.chat(
                messages=inputs["messages"],
                sampling_params=sampling_params,
                use_tqdm=False
            )
            
            if outputs and len(outputs) > 0:
                return outputs[0].outputs[0].text.strip()
            
            return None
            
        except Exception as e:
            print(f"Error during generation: {e}")
            return None
    
    def batch_generate(
        self,
        inputs: List[Dict[str, Any]],
        max_new_tokens: int = 512,
        batch_size: int = 1,
        **kwargs
    ) -> List[str]:
        """Batch generation using vLLM's native batching"""
        try:
            # Prepare all messages
            all_messages = []
            for item in inputs:
                processed = self.preprocess_input(
                    text=item.get('text'),
                    image=item.get('image')
                )
                all_messages.append(processed["messages"])
            
            # Update sampling parameters
            sampling_params = SamplingParams(
                temperature=kwargs.get('temperature', 0.0),
                max_tokens=max_new_tokens,
                stop=kwargs.get('stop', ["</s>", "[/INST]"])
            )
            
            # Batch generate
            outputs = self.model.chat(
                messages=all_messages,
                sampling_params=sampling_params,
                use_tqdm=True
            )
            
            # Extract responses
            results = []
            for output in outputs:
                if output and output.outputs:
                    results.append(output.outputs[0].text.strip())
                else:
                    results.append(None)
            
            return results
            
        except Exception as e:
            print(f"Error during batch generation: {e}")
            # Fallback to sequential processing
            return super().batch_generate(inputs, max_new_tokens, batch_size, **kwargs)