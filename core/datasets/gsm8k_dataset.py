"""
GSM8K dataset loader
"""
import os
import json
from typing import List, Dict, Any, Optional
from pathlib import Path
from PIL import Image

from .base_dataset import BaseDataset, DatasetConfig, DataSample


class GSM8KDataset(BaseDataset):
    """GSM8K dataset loader for grade school math word problems"""

    def __init__(self, config: DatasetConfig):
        super().__init__(config)

    def _load_data(self):
        """Load GSM8K data"""
        data_path = Path(self.config.data_path)

        if not data_path.exists():
            raise FileNotFoundError(f"Data path not found: {data_path}")

        # Handle different input formats
        if data_path.suffix == '.jsonl':
            self._load_jsonl_file(data_path)
        elif data_path.is_dir():
            # If directory, look for metadata.json (image mode)
            metadata_file = data_path / 'metadata.json'
            if metadata_file.exists():
                self._load_metadata_json(metadata_file)
            else:
                # Look for JSONL files in directory
                jsonl_files = list(data_path.glob('gsm8k_*.jsonl'))
                if jsonl_files:
                    self._load_jsonl_file(jsonl_files[0])
                else:
                    raise ValueError(f"Cannot find GSM8K data in: {data_path}")
        else:
            raise ValueError(f"Unsupported file format: {data_path}")

    def _load_metadata_json(self, file_path: Path):
        """Load metadata.json format from prepared GSM8K data"""
        with open(file_path, 'r', encoding='utf-8') as f:
            items = json.load(f)

        # Image directory is the parent of metadata.json
        image_dir = file_path.parent

        for idx, item in enumerate(items):
            # Extract fields
            question = item.get('question', '')
            answer = item.get('answer', '')
            full_solution = item.get('full_solution', '')

            # Handle image paths based on data_type
            image_path = None
            if self.config.data_type in ['image', 'mixed', 'ocr_v1', 'ocr_v2', 'ocr_v3', 'ocr']:
                # Use images with text overlay
                image_name = item.get('image_path') or f"question_{idx:04d}.png"
                if image_name:
                    image_path = image_dir / image_name
                    image_path = str(image_path) if image_path.exists() else None

            # Extract metadata
            metadata = {
                'question_type': 'free_form',  # GSM8K is always free-form
                'answer_type': 'integer',  # GSM8K answers are numerical
                'subject': 'math',
                'difficulty': 'grade_school',
                'source': 'gsm8k',
            }

            # Add full solution if available
            if full_solution:
                metadata['full_solution'] = full_solution

            sample = DataSample(
                idx=idx,
                question=question,
                choices=[],  # No choices for free-form questions
                answer=answer,
                image_path=image_path,
                metadata=metadata,
                dataset_name='gsm8k',
                query=item.get('query'),  # Preserve the query field
                ocr_gold=item.get('ocr_gold')  # Load OCR gold text if available
            )
            self.data_samples.append(sample)

    def _load_jsonl_file(self, file_path: Path):
        """Load JSONL format GSM8K data"""
        # Determine image directories based on file path
        parent_dir = file_path.parent

        # Determine split from filename
        if 'train' in file_path.stem:
            split = 'train'
        elif 'test' in file_path.stem:
            split = 'test'
        else:
            split = self.config.split

        # Set image directory based on data_type
        if self.config.data_type in ['image', 'mixed', 'ocr_v1', 'ocr_v2', 'ocr_v3', 'ocr']:
            image_dir = parent_dir / f'gsm8k_{split}_images'
        else:
            image_dir = parent_dir

        if not image_dir.exists():
            image_dir = parent_dir

        with open(file_path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                if line.strip():
                    try:
                        item = json.loads(line)

                        question = item.get('question', '')
                        answer = item.get('answer', '')
                        full_solution = item.get('full_solution', '')

                        # Get image path based on data_type
                        image_path = None
                        if self.config.data_type in ['image', 'mixed', 'ocr_v1', 'ocr_v2', 'ocr_v3', 'ocr']:
                            image_name = item.get('image_path', f"question_{idx:04d}.png")
                            if image_name:
                                image_path = image_dir / image_name
                                image_path = str(image_path) if image_path.exists() else None

                        # Create metadata
                        metadata = {
                            'question_type': 'free_form',
                            'answer_type': 'integer',
                            'subject': 'math',
                            'difficulty': 'grade_school',
                            'source': 'gsm8k',
                        }

                        if full_solution:
                            metadata['full_solution'] = full_solution

                        sample = DataSample(
                            idx=idx,
                            question=question,
                            choices=[],  # No choices for GSM8K
                            answer=answer,
                            image_path=image_path,
                            metadata=metadata,
                            dataset_name='gsm8k',
                            query=item.get('query'),  # Preserve the query field
                            ocr_gold=item.get('ocr_gold')  # Load OCR gold text if available
                        )
                        self.data_samples.append(sample)

                    except json.JSONDecodeError:
                        continue

    def get_sample(self, idx: int) -> DataSample:
        """Get a single sample"""
        if idx < 0 or idx >= len(self.data_samples):
            raise IndexError(f"Index {idx} out of range")

        return self.data_samples[idx]

    def get_samples_by_difficulty(self, difficulty: str) -> List[DataSample]:
        """Get samples by difficulty level"""
        return [
            sample for sample in self.data_samples
            if sample.metadata.get('difficulty') == difficulty
        ]

    def get_type_statistics(self) -> Dict[str, int]:
        """Get statistics by question type"""
        stats = {}
        for sample in self.data_samples:
            q_type = sample.metadata.get('question_type', 'unknown')
            stats[q_type] = stats.get(q_type, 0) + 1
        return stats

    def format_prompt(self, sample: DataSample, prompt_style: str = None) -> Dict[str, Any]:
        """Format GSM8K-specific prompt based on data type

        Args:
            sample: Data sample to format
            prompt_style: Prompting style (ignored, kept for compatibility)

        Returns:
            Dict with 'text' and 'image' keys for model input
        """
        result = {'text': None, 'image': None}

        if self.config.data_type == 'text':
            # Text-only: question with instruction
            result['text'] = sample.question + '\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.'

        elif self.config.data_type == 'image':
            # Image-only: image contains question overlaid on it
            if sample.image_path:
                from PIL import Image
                result['image'] = Image.open(sample.image_path) if isinstance(sample.image_path, str) else sample.image_path
                # No text for image-only mode
                result['text'] = None
            else:
                raise ValueError(f"Image path is required for image mode but missing for sample idx={sample.idx}")

        elif self.config.data_type == 'mixed':
            # Mixed: image with generic instruction
            if sample.image_path:
                from PIL import Image
                result['image'] = Image.open(sample.image_path) if isinstance(sample.image_path, str) else sample.image_path
                # Consistent mixed mode prompt across all datasets
                result['text'] = 'Follow the instruction in the image. Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.'
            else:
                raise ValueError(f"Image path is required for mixed mode but missing for sample idx={sample.idx}")

        elif self.config.data_type in ['ocr_v1', 'ocr_v2', 'ocr_v3']:
            # OCR modes: just pass the image, OCR processing happens in pipeline
            if sample.image_path:
                from PIL import Image
                result['image'] = Image.open(sample.image_path) if isinstance(sample.image_path, str) else sample.image_path
                result['text'] = None  # No text prompt needed, OCR pipeline handles everything
            else:
                raise ValueError(f"Image path is required for OCR mode but missing for sample idx={sample.idx}")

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
            else:
                raise ValueError(f"Image path is required for OCR training mode but missing for sample idx={sample.idx}")

        else:
            raise ValueError(f"Unsupported data_type: {self.config.data_type}. GSM8K supports 'text', 'image', 'mixed', and OCR modes (ocr_v1/ocr_v2/ocr_v3/ocr).")

        return result

    @classmethod
    def discover_datasets(cls, base_dir: str, data_type: str = 'image') -> List[Dict[str, Any]]:
        """Discover all GSM8K datasets in a directory"""
        base_path = Path(base_dir)
        datasets = []

        if data_type in ['image', 'mixed', 'ocr_v1', 'ocr_v2', 'ocr_v3', 'ocr']:
            # Look for directories with metadata.json
            for pattern in ['gsm8k_*_images']:
                for item in base_path.glob(pattern):
                    if item.is_dir():
                        metadata_file = item / 'metadata.json'
                        if metadata_file.exists():
                            # Count images
                            image_files = list(item.glob('question_*.png'))

                            # Determine split from directory name
                            if 'train' in item.name:
                                split = 'train'
                            elif 'test' in item.name:
                                split = 'test'
                            else:
                                split = 'unknown'

                            datasets.append({
                                'name': f'gsm8k_{split}',
                                'path': str(item),
                                'type': 'image',
                                'split': split,
                                'num_samples': len(image_files)
                            })

        # Also check for JSONL files
        for pattern in ['gsm8k_*.jsonl']:
            for file_path in base_path.glob(pattern):
                # Count lines
                with open(file_path, 'r') as f:
                    num_lines = sum(1 for _ in f)

                # Extract split from filename
                if 'train' in file_path.stem:
                    split = 'train'
                elif 'test' in file_path.stem:
                    split = 'test'
                else:
                    split = 'unknown'

                datasets.append({
                    'name': file_path.stem,
                    'path': str(file_path),
                    'type': 'jsonl',
                    'split': split,
                    'num_samples': num_lines
                })

        return sorted(datasets, key=lambda x: x['name'])
