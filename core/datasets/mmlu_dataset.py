"""
MMLU dataset loader
"""
import os
import json
import glob
from typing import List, Dict, Any, Optional
from pathlib import Path
from PIL import Image

from .base_dataset import BaseDataset, DatasetConfig, DataSample


class MMLUDataset(BaseDataset):
    """MMLU dataset loader for both text and image formats"""
    
    # MMLU category mapping
    CATEGORIES = {
        'stem': [
            'abstract_algebra', 'anatomy', 'astronomy', 'college_biology', 'college_chemistry',
            'college_computer_science', 'college_mathematics', 'college_physics', 'computer_security',
            'conceptual_physics', 'electrical_engineering', 'elementary_mathematics', 'high_school_biology',
            'high_school_chemistry', 'high_school_computer_science', 'high_school_mathematics',
            'high_school_physics', 'high_school_statistics', 'machine_learning'
        ],
        'humanities': [
            'formal_logic', 'high_school_european_history', 'high_school_us_history', 
            'high_school_world_history', 'international_law', 'jurisprudence', 'logical_fallacies',
            'moral_disputes', 'moral_scenarios', 'philosophy', 'prehistory', 'professional_law',
            'world_religions'
        ],
        'social_sciences': [
            'econometrics', 'high_school_geography', 'high_school_government_and_politics',
            'high_school_macroeconomics', 'high_school_microeconomics', 'high_school_psychology',
            'human_sexuality', 'professional_psychology', 'public_relations', 'security_studies',
            'sociology', 'us_foreign_policy'
        ],
        'other': [
            'business_ethics', 'clinical_knowledge', 'college_medicine', 'global_facts', 'human_aging',
            'management', 'marketing', 'medical_genetics', 'miscellaneous', 'nutrition',
            'professional_accounting', 'professional_medicine', 'virology'
        ]
    }
    
    def __init__(self, config: DatasetConfig):
        self.dataset_name = None
        self.category = None
        super().__init__(config)
    
    def _load_data(self):
        """Load MMLU data based on data type"""
        data_path = Path(self.config.data_path)

        if not data_path.exists():
            raise FileNotFoundError(f"Data path not found: {data_path}")

        if data_path.is_file():
            # Single file (JSONL for text data)
            if data_path.suffix == '.jsonl':
                self._load_jsonl_file(data_path)
            else:
                raise ValueError(f"Unsupported file format: {data_path.suffix}")
        else:
            # Directory (image data or multiple text files)
            if self.config.data_type in ['image', 'mixed', 'mixed_ablate', 'mixed_ablate2', 'ocr_v1', 'ocr_v2', 'ocr_v3', 'ocr']:
                # Check if this is a base directory with subject subdirectories
                subdirs = [d for d in data_path.iterdir() if d.is_dir()]
                if subdirs and any((d / 'metadata.json').exists() for d in subdirs):
                    # Load all subject directories
                    for subdir in sorted(subdirs):
                        if (subdir / 'metadata.json').exists():
                            self._load_image_dataset(subdir)
                else:
                    # Single subject directory
                    self._load_image_dataset(data_path)
            else:
                self._load_text_datasets(data_path)
    
    def _load_jsonl_file(self, file_path: Path):
        """Load JSONL format MMLU data"""
        self.dataset_name = file_path.stem.replace(f'_{self.config.split}', '')
        self.category = self._get_category(self.dataset_name)
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                if line.strip():
                    try:
                        data = json.loads(line)
                        sample = DataSample(
                            idx=idx,
                            question=data['question'],
                            choices=data['choices'],
                            answer=data['answer'],
                            metadata={'subject': self.dataset_name},
                            dataset_name=self.dataset_name
                        )
                        self.data_samples.append(sample)
                    except json.JSONDecodeError as e:
                        print(f"Error parsing line {idx}: {e}")
                        continue
    
    def _load_image_dataset(self, dir_path: Path):
        """Load image format MMLU data"""
        self.dataset_name = dir_path.name
        self.category = self._get_category(self.dataset_name)
        
        # Load metadata
        metadata_file = dir_path / 'metadata.json'
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
        
        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        # Load each question
        for idx, item in enumerate(metadata):
            image_path = dir_path / f"question_{idx:04d}.png"

            sample = DataSample(
                idx=idx,
                question=item['question'],
                choices=item['choices'],
                answer=item['answer'],
                image_path=str(image_path) if image_path.exists() else None,
                metadata={'subject': self.dataset_name},
                dataset_name=self.dataset_name,
                ocr_gold=item.get('ocr_gold')  # Load OCR gold text if available
            )
            self.data_samples.append(sample)
    
    def _load_text_datasets(self, dir_path: Path):
        """Load multiple text datasets from directory"""
        pattern = f"*_{self.config.split}.jsonl"
        jsonl_files = list(dir_path.glob(pattern))
        
        if not jsonl_files:
            raise FileNotFoundError(f"No JSONL files found matching pattern: {pattern}")
        
        for file_path in sorted(jsonl_files):
            dataset_name = file_path.stem.replace(f'_{self.config.split}', '')
            category = self._get_category(dataset_name)
            
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_idx, line in enumerate(f):
                    if line.strip():
                        try:
                            data = json.loads(line)
                            sample = DataSample(
                                idx=len(self.data_samples),
                                question=data['question'],
                                choices=data['choices'],
                                answer=data['answer'],
                                metadata={'subject': dataset_name, 'category': category},
                                dataset_name=dataset_name
                            )
                            self.data_samples.append(sample)
                        except json.JSONDecodeError:
                            continue
    
    def _get_category(self, dataset_name: str) -> str:
        """Get category for a dataset"""
        base_name = dataset_name.replace('_dev', '').replace('_test', '').replace('_train', '')
        
        for category, subjects in self.CATEGORIES.items():
            if base_name in subjects:
                return category
        
        return 'unknown'
    
    def get_sample(self, idx: int) -> DataSample:
        """Get a single sample"""
        if idx < 0 or idx >= len(self.data_samples):
            raise IndexError(f"Index {idx} out of range for dataset size {len(self.data_samples)}")
        
        return self.data_samples[idx]
    
    def get_samples_by_category(self, category: str) -> List[DataSample]:
        """Get all samples from a specific category"""
        return [
            sample for sample in self.data_samples
            if sample.metadata.get('category') == category
        ]
    
    def get_category_statistics(self) -> Dict[str, Dict[str, int]]:
        """Get statistics by category"""
        stats = {}

        for sample in self.data_samples:
            category = sample.metadata.get('category', 'unknown')
            if category not in stats:
                stats[category] = {'count': 0, 'subjects': set()}

            stats[category]['count'] += 1
            if sample.dataset_name:
                stats[category]['subjects'].add(sample.dataset_name)

        # Convert sets to counts
        for category in stats:
            stats[category]['num_subjects'] = len(stats[category]['subjects'])
            stats[category]['subjects'] = list(stats[category]['subjects'])

        return stats

    def format_prompt(self, sample: DataSample, prompt_style: str = 'default') -> Dict[str, Any]:
        """Format MMLU-specific prompt based on data type and style

        Args:
            sample: Data sample to format
            prompt_style: Prompting style ('default', 'cot')

        Returns:
            Dict with 'text' and 'image' keys for model input
        """
        result = {'text': None, 'image': None}

        # Determine what to return based on data_type
        if self.config.data_type == 'text':
            # Text-only: prompt matching the image text format
            result['text'] = f"""{sample.question}
Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.
A. {sample.choices[0]}
B. {sample.choices[1]}
C. {sample.choices[2]}
D. {sample.choices[3]}"""

        elif self.config.data_type == 'image':
            # Image-only: image contains everything, no text
            if sample.image_path:
                from PIL import Image
                result['image'] = Image.open(sample.image_path) if isinstance(sample.image_path, str) else sample.image_path
                result['text'] = None

        elif self.config.data_type == 'mixed':
            # Mixed: both image and text instruction
            if sample.image_path:
                from PIL import Image
                result['image'] = Image.open(sample.image_path) if isinstance(sample.image_path, str) else sample.image_path

                # Consistent mixed mode prompt across all datasets
                result['text'] = "Follow the instruction in the image. Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."

        elif self.config.data_type == 'mixed_ablate':
            # Mixed ablate: simplified prompt with image
            if sample.image_path:
                from PIL import Image
                result['image'] = Image.open(sample.image_path) if isinstance(sample.image_path, str) else sample.image_path

                # Simplified prompt without question details
                result['text'] = "Please look at this multiple choice question and provide the answer. Respond with just the letter of the correct answer (A, B, C, or D).\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."

        elif self.config.data_type == 'mixed_ablate2':
            # Mixed ablate2: even more simplified prompt with image
            if sample.image_path:
                from PIL import Image
                result['image'] = Image.open(sample.image_path) if isinstance(sample.image_path, str) else sample.image_path

                # Even more simplified prompt
                result['text'] = "Please look at this question and provide the answer. Respond with just the letter of the correct answer.\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."

        elif self.config.data_type in ['ocr_v1', 'ocr_v2', 'ocr_v3']:
            # OCR modes: just pass the image, OCR processing happens in pipeline
            if sample.image_path:
                from PIL import Image
                result['image'] = Image.open(sample.image_path) if isinstance(sample.image_path, str) else sample.image_path
                result['text'] = None

        elif self.config.data_type == 'ocr':
            # OCR training mode: model learns to extract text from image
            # Uses same OCR prompt as ocr_v2 and expects ocr_gold as output
            if sample.image_path:
                from PIL import Image
                result['image'] = Image.open(sample.image_path) if isinstance(sample.image_path, str) else sample.image_path

                # Use OCR v2 prompt format
                result['text'] = """You are an Optical Character Recognition (OCR) model. Your task is to extract all readable text from the provided image.

Instructions:
1. Identify and transcribe all visible text exactly as it appears, including numbers, punctuation, and symbols.
2. Preserve line breaks and spacing whenever possible.
3. For structured content (tables, forms, equations, lists), format using simple text notation:
   - Tables: use tabs or | separators between columns
   - Lists: use bullet points (-) or numbers
   - Equations: reproduce mathematical symbols faithfully
4. If a word or section is unclear, write [illegible] in its place.
5. Do not interpret, summarize, or translate the text—transcribe it exactly as shown.

Please extract all text from this image:"""

                # Gold OCR output for training
                result['ocr_gold'] = sample.ocr_gold

        return result
    
    @classmethod
    def discover_datasets(cls, base_dir: str, data_type: str = 'image') -> List[Dict[str, Any]]:
        """Discover all MMLU datasets in a directory"""
        base_path = Path(base_dir)
        datasets = []
        
        if data_type in ['image', 'mixed', 'mixed_ablate', 'mixed_ablate2', 'ocr_v1', 'ocr_v2', 'ocr_v3', 'ocr']:
            # Look for directories with metadata.json
            for item in base_path.iterdir():
                if item.is_dir():
                    metadata_file = item / 'metadata.json'
                    if metadata_file.exists():
                        image_files = list(item.glob('question_*.png'))
                        datasets.append({
                            'name': item.name,
                            'path': str(item),
                            'type': 'image',
                            'num_samples': len(image_files)
                        })

        else:  # text
            # Look for JSONL files
            for pattern in ['*_test.jsonl', '*_dev.jsonl', '*_train.jsonl']:
                for file_path in base_path.glob(pattern):
                    # Count lines
                    with open(file_path, 'r') as f:
                        num_lines = sum(1 for _ in f)
                    
                    split = file_path.stem.split('_')[-1]
                    name = file_path.stem.replace(f'_{split}', '')
                    
                    datasets.append({
                        'name': name,
                        'path': str(file_path),
                        'type': 'text',
                        'split': split,
                        'num_samples': num_lines
                    })
        
        return sorted(datasets, key=lambda x: x['name'])