"""
HumanEval dataset loader for code generation evaluation
"""
import os
import json
from typing import List, Dict, Any, Optional
from pathlib import Path
from PIL import Image

from .base_dataset import BaseDataset, DatasetConfig, DataSample


class HumanEvalDataset(BaseDataset):
    """HumanEval dataset loader for programming problems"""

    def __init__(self, config: DatasetConfig):
        super().__init__(config)

    def _load_data(self):
        """Load HumanEval data"""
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
                jsonl_files = list(data_path.glob('humaneval_*.jsonl'))
                if jsonl_files:
                    self._load_jsonl_file(jsonl_files[0])
                else:
                    raise ValueError(f"Cannot find HumanEval data in: {data_path}")
        else:
            raise ValueError(f"Unsupported file format: {data_path}")

    def _load_metadata_json(self, file_path: Path):
        """Load metadata.json format from prepared HumanEval data"""
        with open(file_path, 'r', encoding='utf-8') as f:
            items = json.load(f)

        # Image directory is the parent of metadata.json
        image_dir = file_path.parent

        for idx, item in enumerate(items):
            # Extract fields
            task_id = item.get('task_id', f'HumanEval/{idx}')
            prompt = item.get('prompt', '')
            canonical_solution = item.get('canonical_solution', '')
            test = item.get('test', '')
            entry_point = item.get('entry_point', '')

            # Handle image paths based on data_type
            image_path = None
            if self.config.data_type in ['image', 'mixed', 'ocr_v1', 'ocr_v2', 'ocr_v3', 'ocr']:
                # Use images with code overlay
                image_name = item.get('image_path') or f"problem_{idx:04d}.png"
                if image_name:
                    image_path = image_dir / image_name
                    image_path = str(image_path) if image_path.exists() else None

            # Extract metadata
            metadata = {
                'task_id': task_id,
                'question_type': 'code_completion',
                'answer_type': 'code',
                'subject': 'programming',
                'difficulty': 'varied',
                'source': 'humaneval',
                'entry_point': entry_point,
                'test': test,
                'canonical_solution': canonical_solution
            }

            sample = DataSample(
                idx=idx,
                question=prompt,
                choices=[],  # No multiple choice for code generation
                answer=canonical_solution,  # The canonical solution
                image_path=image_path,
                metadata=metadata,
                dataset_name='humaneval',
                query=item.get('query'),
                ocr_gold=item.get('ocr_gold')
            )
            self.data_samples.append(sample)

    def _load_jsonl_file(self, file_path: Path):
        """Load JSONL format HumanEval data"""
        # Determine image directories based on file path
        parent_dir = file_path.parent

        # Image directory for HumanEval
        image_dir = parent_dir / 'humaneval_test_images'

        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue

                try:
                    item = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"Warning: Skipping invalid JSON at line {line_num + 1}: {e}")
                    continue

                # Extract fields
                task_id = item.get('task_id', f'HumanEval/{line_num}')
                prompt = item.get('prompt', '')
                canonical_solution = item.get('canonical_solution', '')
                test = item.get('test', '')
                entry_point = item.get('entry_point', '')
                idx = item.get('index', line_num)

                # Determine image path based on data_type
                image_path = None
                if self.config.data_type in ['image', 'mixed', 'ocr_v1', 'ocr_v2', 'ocr_v3', 'ocr']:
                    image_name = f"problem_{idx:04d}.png"
                    potential_image_path = image_dir / image_name
                    if potential_image_path.exists():
                        image_path = str(potential_image_path)

                # Extract metadata
                metadata = {
                    'task_id': task_id,
                    'question_type': 'code_completion',
                    'answer_type': 'code',
                    'subject': 'programming',
                    'difficulty': 'varied',
                    'source': 'humaneval',
                    'entry_point': entry_point,
                    'test': test,
                    'canonical_solution': canonical_solution
                }

                sample = DataSample(
                    idx=idx,
                    question=prompt,
                    choices=[],
                    answer=canonical_solution,
                    image_path=image_path,
                    metadata=metadata,
                    dataset_name='humaneval',
                    query=f"Complete the following Python function:\n\n{entry_point}",
                    ocr_gold=prompt
                )
                self.data_samples.append(sample)

    def get_sample(self, idx: int) -> DataSample:
        """Get a single sample by index"""
        if idx < 0 or idx >= len(self.data_samples):
            raise IndexError(f"Index {idx} out of range")
        return self.data_samples[idx]

    def format_prompt(self, sample, prompt_style=None):
        """
        Format prompt for model input - specific to HumanEval code generation

        Args:
            sample: DataSample object
            prompt_style: Optional prompt style (not used for HumanEval)

        Returns:
            Formatted prompt dict with text/image
        """
        result = {}

        if self.config.data_type == 'text':
            # Text mode: provide the code prompt matching the image text format
            result['text'] = sample.question + '\n\nComplete the function above. Enclose only the complete function implementation within <answer> and </answer>. Do not include any additional text inside the tags.'
        elif self.config.data_type == 'image':
            # Image mode: use rendered code image
            if sample.image_path:
                result['image'] = sample.image_path
                result['text'] = ''  # Empty text for pure image mode
            else:
                # Fallback to text if no image
                result['text'] = sample.question + '\n\nComplete the function above. Enclose only the complete function implementation within <answer> and </answer>. Do not include any additional text inside the tags.'
        elif self.config.data_type == 'mixed':
            # Mixed mode: both text and image with consistent prompt
            if sample.image_path:
                result['image'] = sample.image_path
            # Consistent mixed mode prompt across all datasets
            result['text'] = 'Follow the instruction in the image. Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.'
        elif self.config.data_type in ['ocr', 'ocr_v1', 'ocr_v2', 'ocr_v3']:
            # OCR modes: use image with OCR processing
            if sample.image_path:
                result['image'] = sample.image_path
                result['text'] = ''
            else:
                result['text'] = sample.question + '\n\nComplete the function above. Enclose only the complete function implementation within <answer> and </answer>. Do not include any additional text inside the tags.'

        return result

    @staticmethod
    def discover_datasets(data_dir: str) -> List[str]:
        """
        Discover available HumanEval datasets in a directory

        Args:
            data_dir: Directory to search

        Returns:
            List of dataset paths found
        """
        data_path = Path(data_dir)
        datasets = []

        # Look for humaneval_test directories
        for pattern in ['humaneval_test', 'humaneval_test_images']:
            matches = list(data_path.glob(f'**/{pattern}'))
            datasets.extend([str(m) for m in matches if m.exists()])

        # Look for humaneval JSONL files
        jsonl_files = list(data_path.glob('**/humaneval_*.jsonl'))
        datasets.extend([str(f) for f in jsonl_files])

        return sorted(list(set(datasets)))

    def get_test_cases(self, sample_idx: int) -> str:
        """
        Get test cases for a specific problem

        Args:
            sample_idx: Sample index

        Returns:
            Test code string
        """
        sample = self.get_sample(sample_idx)
        return sample.metadata.get('test', '')

    def get_entry_point(self, sample_idx: int) -> str:
        """
        Get entry point (function name) for a specific problem

        Args:
            sample_idx: Sample index

        Returns:
            Entry point function name
        """
        sample = self.get_sample(sample_idx)
        return sample.metadata.get('entry_point', '')

    def get_task_id(self, sample_idx: int) -> str:
        """
        Get task ID for a specific problem

        Args:
            sample_idx: Sample index

        Returns:
            Task ID string
        """
        sample = self.get_sample(sample_idx)
        return sample.metadata.get('task_id', f'HumanEval/{sample_idx}')
