"""
InternLM/InternVL model implementation
"""
import torch
from typing import Optional, Any, Dict, List
from PIL import Image
from transformers import AutoTokenizer, AutoModel
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
import numpy as np

from .base_model import BaseVLMModel, ModelConfig

# Constants for image preprocessing
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class InternLMModel(BaseVLMModel):
    """InternVL model implementation"""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.generation_config = None
        self.image_transform = None
        
    def load_model(self):
        """Load InternVL model and tokenizer"""
        print(f"Loading InternVL model: {self.config.model_name}...")
        
        # Load model with trust_remote_code for InternVL
        self.model = AutoModel.from_pretrained(
            self.config.model_name,
            torch_dtype=self.config.dtype,
            trust_remote_code=True,
            device_map="auto" if self.config.device == 'cuda' else None,
            cache_dir=self.config.cache_dir
        )
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True,
            cache_dir=self.config.cache_dir
        )
        
        # Set generation config
        self.generation_config = dict(
            max_new_tokens=512,
            do_sample=False,
            temperature=0.0,
            num_beams=1
        )

        # Initialize image transform
        self.image_transform = self._build_transform(input_size=448)

        # Set model to eval mode
        self.model.eval()

        # Initialize img_context_token_id for text-only generation compatibility
        if not hasattr(self.model, 'img_context_token_id') or self.model.img_context_token_id is None:
            # Get the image context token from tokenizer
            if hasattr(self.tokenizer, 'img_context_token'):
                self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.img_context_token)
            elif '<IMG_CONTEXT>' in self.tokenizer.get_vocab():
                self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
            else:
                # Fallback: use a placeholder token ID if image context token not found
                self.model.img_context_token_id = self.tokenizer.unk_token_id
                print("Warning: img_context_token_id not found, using unk_token_id as fallback")

        print("InternVL model loaded successfully")
    
    def _build_transform(self, input_size):
        """Build image transformation pipeline"""
        MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
        transform = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD)
        ])
        return transform

    def _find_closest_aspect_ratio(self, aspect_ratio, target_ratios, width, height, image_size):
        """Find the closest aspect ratio"""
        best_ratio_diff = float('inf')
        best_ratio = (1, 1)
        area = width * height
        for ratio in target_ratios:
            target_aspect_ratio = ratio[0] / ratio[1]
            ratio_diff = abs(aspect_ratio - target_aspect_ratio)
            if ratio_diff < best_ratio_diff:
                best_ratio_diff = ratio_diff
                best_ratio = ratio
            elif ratio_diff == best_ratio_diff:
                if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                    best_ratio = ratio
        return best_ratio

    def _dynamic_preprocess(self, image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
        """Dynamic preprocessing for images"""
        orig_width, orig_height = image.size
        aspect_ratio = orig_width / orig_height

        # Calculate the existing image aspect ratio
        target_ratios = set(
            (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
            i * j <= max_num and i * j >= min_num)
        target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

        # Find the closest aspect ratio to the target
        target_aspect_ratio = self._find_closest_aspect_ratio(
            aspect_ratio, target_ratios, orig_width, orig_height, image_size)

        # Calculate the target width and height
        target_width = image_size * target_aspect_ratio[0]
        target_height = image_size * target_aspect_ratio[1]
        blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

        # Resize the image
        resized_img = image.resize((target_width, target_height))
        processed_images = []
        for i in range(blocks):
            row = i // target_aspect_ratio[0]
            col = i % target_aspect_ratio[0]
            box = (
                col * image_size,
                row * image_size,
                (col + 1) * image_size,
                (row + 1) * image_size
            )
            # Split the image
            split_img = resized_img.crop(box)
            processed_images.append(split_img)
        assert len(processed_images) == blocks
        if use_thumbnail and len(processed_images) != 1:
            thumbnail_img = image.resize((image_size, image_size))
            processed_images.append(thumbnail_img)
        return processed_images

    def _load_image_for_internvl(self, image_input, input_size=448, max_num=12):
        """Load and preprocess image for InternVL"""
        try:
            if isinstance(image_input, str):
                image = Image.open(image_input).convert('RGB')
            elif isinstance(image_input, Image.Image):
                image = image_input.convert('RGB')
            else:
                raise ValueError(f"Unsupported image type: {type(image_input)}")

            images = self._dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
            pixel_values = [self.image_transform(img) for img in images]
            pixel_values = torch.stack(pixel_values)
            return pixel_values

        except Exception as e:
            print(f"Error loading image: {e}")
            raise

    def preprocess_input(
        self,
        text: Optional[str] = None,
        image: Optional[Any] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Preprocess inputs for InternVL model"""
        if image is not None:
            # Handle image input using custom preprocessing
            pixel_values = self._load_image_for_internvl(image, input_size=448, max_num=12)
            pixel_values = pixel_values.to(self.config.dtype).to(self.config.device)

            # Prepare question with image
            if text:
                question = f"<image>\n{text}"
            else:
                question = "<image>"

            return {
                "pixel_values": pixel_values,
                "question": question,
                "has_image": True
            }
        else:
            # Text only mode
            return {
                "question": text,
                "has_image": False
            }
    
    def generate(
        self,
        text: Optional[str] = None,
        image: Optional[Any] = None,
        max_new_tokens: int = 512,
        **kwargs
    ) -> str:
        """Generate response using InternVL model"""
        try:
            inputs = self.preprocess_input(text, image)

            # Update generation config
            gen_config = self.generation_config.copy()
            gen_config['max_new_tokens'] = max_new_tokens

            # Filter out parameters that aren't valid for the model's generate function
            # data_type is used by the pipeline but not by the model
            invalid_params = {'data_type'}
            filtered_kwargs = {k: v for k, v in kwargs.items() if k not in invalid_params}
            gen_config.update(filtered_kwargs)
            
            if inputs['has_image']:
                # Generate with image
                with torch.no_grad():
                    response = self.model.chat(
                        self.tokenizer,
                        inputs['pixel_values'],
                        inputs['question'],
                        gen_config
                    )
            else:
                # Text-only generation using chat interface
                with torch.no_grad():
                    # Use the chat method with None pixel_values for text-only
                    response = self.model.chat(
                        self.tokenizer,
                        None,  # No image
                        inputs['question'],
                        gen_config
                    )
            
            return response.strip()
            
        except Exception as e:
            import traceback
            print(f"Error during generation: {e}")
            print("Full traceback:")
            traceback.print_exc()
            return None
    
    def batch_generate(
        self,
        inputs: List[Dict[str, Any]],
        max_new_tokens: int = 512,
        batch_size: int = 1,
        **kwargs
    ) -> List[str]:
        """Batch generation for InternVL"""
        results = []
        
        # Process in batches
        for i in range(0, len(inputs), batch_size):
            batch = inputs[i:i + batch_size]
            
            for item in batch:
                response = self.generate(
                    text=item.get('text'),
                    image=item.get('image'),
                    max_new_tokens=max_new_tokens,
                    **kwargs
                )
                results.append(response)
        
        return results