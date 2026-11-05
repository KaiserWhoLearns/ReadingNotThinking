"""
Factory for creating model instances
"""
from typing import Dict, Type, Optional, Any
from .base_model import BaseVLMModel, ModelConfig
from .qwen_model import QwenModel

# Conditional imports
try:
    from .gemma_model import GemmaModel
except ImportError:
    GemmaModel = None

try:
    from .pixtral_model import PixtralModel
except ImportError:
    PixtralModel = None

try:
    from .internlm_model import InternLMModel
except ImportError:
    InternLMModel = None

try:
    from .gpt5_model import GPT5Model
except ImportError:
    GPT5Model = None


class ModelFactory:
    """Factory class for creating VLM model instances"""

    # Model registry mapping model types to their implementations
    # Only include models that are available
    _models: Dict[str, Type[BaseVLMModel]] = {
        'qwen': QwenModel,
        'qwen2': QwenModel,  # Qwen2-VL (original)
        'qwen7b': QwenModel,  # Qwen2.5-VL-7B
        'qwen32b': QwenModel,  # Qwen2.5-VL-32B
    }

    # Add optional models if available
    if GemmaModel is not None:
        _models.update({
            'gemma': GemmaModel,
            'gemmae2b': GemmaModel,
            'gemmae4b': GemmaModel,
        })

    if PixtralModel is not None:
        _models.update({
            'pixtral': PixtralModel,
            'mistral': PixtralModel,
        })

    if InternLMModel is not None:
        _models.update({
            'internlm': InternLMModel,
            'internvl': InternLMModel,
        })

    if GPT5Model is not None:
        _models.update({
            'gpt5': GPT5Model,
            'gpt-5': GPT5Model,
        })

    # Default model names for each type
    _default_model_names = {
        'gemma': 'google/gemma-3n-E4B-it',
        'gemmae2b': 'google/gemma-3n-E2B-it',
        'gemmae4b': 'google/gemma-3n-E4B-it',
        'pixtral': 'mistralai/Pixtral-12B-2409',
        'mistral': 'mistralai/Pixtral-12B-2409',
        'qwen': 'Qwen/Qwen2.5-VL-7B-Instruct',  # Default to Qwen2.5-VL-7B
        'qwen2': 'Qwen/Qwen2-VL-7B-Instruct',  # Qwen2-VL (original)
        'qwen7b': 'Qwen/Qwen2.5-VL-7B-Instruct',  # Qwen2.5-VL-7B
        'qwen32b': 'Qwen/Qwen2.5-VL-32B-Instruct',  # Qwen2.5-VL-32B
        'internlm': 'OpenGVLab/InternVL3-8B',
        'internvl': 'OpenGVLab/InternVL3-8B',
        'gpt5': 'gpt-5',
        'gpt-5': 'gpt-5',
    }
    
    @classmethod
    def register_model(cls, model_type: str, model_class: Type[BaseVLMModel]):
        """Register a new model type"""
        cls._models[model_type.lower()] = model_class
    
    @classmethod
    def create_model(
        cls,
        model_type: str,
        model_name: Optional[str] = None,
        device: str = 'cuda',
        dtype: Any = None,
        cache_dir: Optional[str] = None,
        **kwargs
    ) -> BaseVLMModel:
        """
        Create a model instance
        
        Args:
            model_type: Type of model (gemma, pixtral, qwen, qwen2, qwen7b, qwen32b, internlm, gpt5)
            model_name: Specific model name/path (optional)
            device: Device to use ('cuda' or 'cpu')
            dtype: Data type for model weights
            cache_dir: Cache directory for model files
            **kwargs: Additional model-specific arguments
        
        Returns:
            Model instance
        """
        model_type = model_type.lower()
        
        if model_type not in cls._models:
            raise ValueError(
                f"Unknown model type: {model_type}. "
                f"Available types: {list(cls._models.keys())}"
            )
        
        # Use default model name if not provided
        if model_name is None:
            model_name = cls._default_model_names.get(model_type)
            if model_name is None:
                raise ValueError(f"No default model name for type: {model_type}")
        
        # Set default dtype if not provided
        if dtype is None:
            import torch
            dtype = torch.bfloat16 if device == 'cuda' else torch.float32
        
        # Create model config
        config = ModelConfig(
            model_name=model_name,
            device=device,
            dtype=dtype,
            cache_dir=cache_dir,
            additional_args=kwargs
        )
        
        # Create and initialize model
        model_class = cls._models[model_type]
        model = model_class(config)
        model.load_model()
        
        return model
    
    @classmethod
    def get_available_models(cls) -> Dict[str, str]:
        """Get available model types and their default names"""
        return cls._default_model_names.copy()


def get_model(
    model_type: str,
    model_name: Optional[str] = None,
    **kwargs
) -> BaseVLMModel:
    """
    Convenience function to create a model

    Args:
        model_type: Type of model (gemma, pixtral, qwen, qwen2, qwen7b, qwen32b, internlm, gpt5)
        model_name: Specific model name/path (optional)
        **kwargs: Additional model configuration

    Returns:
        Model instance
    """
    return ModelFactory.create_model(model_type, model_name, **kwargs)