"""
Core inference framework for Vision-Language Models
"""
from .models import (
    BaseVLMModel,
    ModelConfig,
    GemmaModel,
    PixtralModel,
    QwenModel,
    InternLMModel,
    ModelFactory,
    get_model
)
from .datasets import (
    BaseDataset,
    DatasetConfig,
    DataSample,
    MMLUDataset,
    DatasetFactory,
    get_dataset
)
from .pipeline import (
    PredictionPipeline,
    PredictionResult,
    EvaluationResults
)

__version__ = "0.1.0"

__all__ = [
    # Models
    'BaseVLMModel',
    'ModelConfig',
    'GemmaModel',
    'PixtralModel',
    'QwenModel',
    'InternLMModel',
    'ModelFactory',
    'get_model',

    # Datasets
    'BaseDataset',
    'DatasetConfig',
    'DataSample',
    'MMLUDataset',
    'DatasetFactory',
    'get_dataset',

    # Pipeline
    'PredictionPipeline',
    'PredictionResult',
    'EvaluationResults',

]