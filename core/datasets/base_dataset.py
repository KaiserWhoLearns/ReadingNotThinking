"""
Base dataset loader class for evaluation datasets
"""
import os
import json
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Iterator, Tuple
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DatasetConfig:
    """Configuration for dataset loading"""
    data_path: str
    data_type: str = 'image'  # 'image', 'text', or 'mixed'
    split: str = 'test'  # 'train', 'dev', 'test'
    batch_size: int = 1
    start_idx: Optional[int] = None
    end_idx: Optional[int] = None
    cache_dir: Optional[str] = None


@dataclass
class DataSample:
    """Single data sample"""
    idx: int
    question: str
    choices: List[str]
    answer: Any  # Can be int or str
    image_path: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    dataset_name: Optional[str] = None
    query: Optional[str] = None  # For datasets that provide formatted queries
    ocr_gold: Optional[str] = None  # Gold OCR text for OCR training mode
    
    def get_answer_index(self) -> int:
        """Get answer as index (0-3 for A-D)"""
        if isinstance(self.answer, int):
            return self.answer
        elif isinstance(self.answer, str):
            if self.answer.upper() in ['A', 'B', 'C', 'D']:
                return ord(self.answer.upper()) - ord('A')
            elif self.answer.isdigit():
                return int(self.answer)
        return -1
    
    def get_answer_letter(self) -> str:
        """Get answer as letter (A-D)"""
        idx = self.get_answer_index()
        if 0 <= idx <= 3:
            return chr(ord('A') + idx)
        return None


class BaseDataset(ABC):
    """Base class for datasets"""
    
    def __init__(self, config: DatasetConfig):
        self.config = config
        self.data_samples = []
        self._load_data()
    
    @abstractmethod
    def _load_data(self):
        """Load dataset into memory"""
        pass
    
    @abstractmethod
    def get_sample(self, idx: int) -> DataSample:
        """Get a single sample by index"""
        pass
    
    def __len__(self) -> int:
        """Return dataset size"""
        start = self.config.start_idx or 0
        end = self.config.end_idx or len(self.data_samples)
        return min(end, len(self.data_samples)) - start
    
    def __getitem__(self, idx: int) -> DataSample:
        """Get item by index"""
        start = self.config.start_idx or 0
        # Adjust index to the actual position in data_samples
        actual_idx = start + idx
        if actual_idx >= len(self.data_samples):
            raise IndexError(f"Index {idx} out of range for subset")
        return self.get_sample(actual_idx)
    
    def __iter__(self) -> Iterator[DataSample]:
        """Iterate over dataset"""
        start = self.config.start_idx or 0
        end = self.config.end_idx or len(self.data_samples)
        
        for i in range(start, min(end, len(self.data_samples))):
            yield self.data_samples[i]
    
    def get_batch(self, batch_idx: int) -> List[DataSample]:
        """Get a batch of samples"""
        # Calculate the range within the subset
        subset_start = self.config.start_idx or 0
        subset_end = self.config.end_idx or len(self.data_samples)
        subset_size = min(subset_end, len(self.data_samples)) - subset_start

        # Calculate batch boundaries within the subset
        batch_start_in_subset = batch_idx * self.config.batch_size
        batch_end_in_subset = min(batch_start_in_subset + self.config.batch_size, subset_size)

        # Convert to actual indices in data_samples
        actual_start = subset_start + batch_start_in_subset
        actual_end = subset_start + batch_end_in_subset

        return [self.data_samples[i] for i in range(actual_start, actual_end)]
    
    def get_num_batches(self) -> int:
        """Get total number of batches"""
        # Use the __len__ method which already handles start/end indices
        total_samples = len(self)
        return (total_samples + self.config.batch_size - 1) // self.config.batch_size
    
    def format_question_for_model(
        self, 
        sample: DataSample,
        include_choices: bool = True,
        prompt_style: str = 'default'
    ) -> str:
        """Format question for model input"""
        if prompt_style == 'default':
            if include_choices:
                prompt = f"""Answer the following multiple choice question. Respond with just the letter of the correct answer (A, B, C, or D).

Question: {sample.question}

Choices:
A. {sample.choices[0]}
B. {sample.choices[1]}
C. {sample.choices[2]}
D. {sample.choices[3]}

Answer:"""
            else:
                prompt = sample.question
        
        elif prompt_style == 'cot':  # Chain of thought
            prompt = f"""Please think step by step and answer the following multiple choice question.

Question: {sample.question}

Choices:
A. {sample.choices[0]}
B. {sample.choices[1]}
C. {sample.choices[2]}
D. {sample.choices[3]}

Let's think step by step:"""
        
        else:
            prompt = sample.question
        
        return prompt
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics"""
        stats = {
            'total_samples': len(self.data_samples),
            'data_type': self.config.data_type,
            'split': self.config.split,
        }
        
        if self.config.start_idx is not None:
            stats['start_idx'] = self.config.start_idx
            stats['end_idx'] = self.config.end_idx or len(self.data_samples)
            stats['processed_samples'] = stats['end_idx'] - stats['start_idx']
        
        return stats