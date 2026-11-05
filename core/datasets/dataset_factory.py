"""
Factory for creating dataset instances
"""
from typing import Dict, Type, Optional, Any, List
from .base_dataset import BaseDataset, DatasetConfig
from .mmlu_dataset import MMLUDataset
from .gsm8k_dataset import GSM8KDataset
from .arc_dataset import ARCDataset
from .humaneval_dataset import HumanEvalDataset


class DatasetFactory:
    """Factory class for creating dataset instances"""

    # Dataset registry
    _datasets: Dict[str, Type[BaseDataset]] = {
        'mmlu': MMLUDataset,
        'gsm8k': GSM8KDataset,
        'arc': ARCDataset,
        'humaneval': HumanEvalDataset,
    }
    
    @classmethod
    def register_dataset(cls, dataset_type: str, dataset_class: Type[BaseDataset]):
        """Register a new dataset type"""
        cls._datasets[dataset_type.lower()] = dataset_class
    
    @classmethod
    def create_dataset(
        cls,
        dataset_type: str,
        data_path: str,
        data_type: str = 'image',
        split: str = 'test',
        batch_size: int = 1,
        start_idx: Optional[int] = None,
        end_idx: Optional[int] = None,
        cache_dir: Optional[str] = None,
        **kwargs
    ) -> BaseDataset:
        """
        Create a dataset instance
        
        Args:
            dataset_type: Type of dataset (mmlu, mathvista, gsm8k, arc, humaneval)
            data_path: Path to dataset
            data_type: Type of data ('image', 'text', 'mixed')
            split: Dataset split ('train', 'dev', 'test')
            batch_size: Batch size for loading
            start_idx: Starting index
            end_idx: Ending index
            cache_dir: Cache directory
            **kwargs: Additional dataset-specific arguments
        
        Returns:
            Dataset instance
        """
        dataset_type = dataset_type.lower()
        
        if dataset_type not in cls._datasets:
            raise ValueError(
                f"Unknown dataset type: {dataset_type}. "
                f"Available types: {list(cls._datasets.keys())}"
            )
        
        # Create dataset config
        config = DatasetConfig(
            data_path=data_path,
            data_type=data_type,
            split=split,
            batch_size=batch_size,
            start_idx=start_idx,
            end_idx=end_idx,
            cache_dir=cache_dir
        )
        
        # Add any additional kwargs to config
        for key, value in kwargs.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        # Create dataset instance
        dataset_class = cls._datasets[dataset_type]
        dataset = dataset_class(config)
        
        return dataset
    
    @classmethod
    def get_available_datasets(cls) -> List[str]:
        """Get list of available dataset types"""
        return list(cls._datasets.keys())


def get_dataset(
    dataset_type: str,
    data_path: str,
    **kwargs
) -> BaseDataset:
    """
    Convenience function to create a dataset
    
    Args:
        dataset_type: Type of dataset (mmlu, mathvista, gsm8k, arc, humaneval)
        data_path: Path to dataset
        **kwargs: Additional configuration
    
    Returns:
        Dataset instance
    """
    return DatasetFactory.create_dataset(dataset_type, data_path, **kwargs)