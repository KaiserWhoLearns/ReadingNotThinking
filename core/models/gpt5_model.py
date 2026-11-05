"""
GPT-5 model implementation using OpenAI API
"""
import os
import base64
from typing import Optional, Any, Dict
from PIL import Image
from io import BytesIO

from .base_model import BaseVLMModel, ModelConfig


class GPT5Model(BaseVLMModel):
    """GPT-5 model implementation using OpenAI API"""

    def __init__(self, config: ModelConfig):
        # GPT-5 doesn't use torch, so skip device check
        self.config = config
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.client = None

    def load_model(self):
        """Load OpenAI client"""
        print(f"Initializing OpenAI client for model: {self.config.model_name}...")

        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "OpenAI package not found. Please install it with: pip install openai"
            )

        # Get API key from environment or config
        api_key = self.config.additional_args.get('api_key') or os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise ValueError(
                "OpenAI API key not found. Please set OPENAI_API_KEY environment variable "
                "or pass 'api_key' in additional_args"
            )

        self.client = OpenAI(api_key=api_key)

        print("OpenAI client initialized successfully")

    def _encode_image(self, image: Any) -> str:
        """Encode image to base64 string"""
        if isinstance(image, str):
            # Load image from path
            image = Image.open(image)

        # Convert PIL Image to base64
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_bytes = buffered.getvalue()
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')

        return f"data:image/png;base64,{img_base64}"

    def preprocess_input(
        self,
        text: Optional[str] = None,
        image: Optional[Any] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Preprocess inputs for GPT-5"""
        content = []

        if image is not None:
            # Add image
            image_url = self._encode_image(image)
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": image_url
                }
            })

        if text is not None:
            # Add text
            content.append({
                "type": "text",
                "text": text
            })

        return {"content": content}

    def generate(
        self,
        text: Optional[str] = None,
        image: Optional[Any] = None,
        max_new_tokens: int = 512,
        **kwargs
    ) -> str:
        """Generate response using GPT-5 Responses API

        Uses the /v1/responses endpoint with input format instead of chat/completions.
        """
        try:
            # Build input content array for Responses API
            content = []

            # Add image first if present (for vision tasks)
            if image is not None:
                image_data = self._encode_image(image)
                content.append({
                    "type": "input_image",
                    "image_url": image_data
                })

            # Add text
            if text is not None:
                content.append({
                    "type": "input_text",
                    "text": text
                })

            if not content:
                print(f"[GPT-5 ERROR] Empty content")
                return ""

            # Prepare input for Responses API
            input_data = [{
                "role": "user",
                "content": content
            }]

            # Make API call using Responses API
            response = self.client.responses.create(
                model=self.config.model_name,
                input=input_data,
                reasoning={"effort": "medium"},  # Appropriate for MMLU
                text={"verbosity": "low"}  # Concise answers
            )

            # Extract output text from response
            output_text = response.output_text if hasattr(response, 'output_text') else ""

            return output_text.strip() if output_text else ""

        except Exception as e:
            import traceback
            print(f"Error during GPT-5 generation: {e}")
            print(f"Full traceback:")
            traceback.print_exc()
            return ""
