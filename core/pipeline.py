"""
Unified prediction pipeline for Vision-Language Models
"""
import os
import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass, asdict
from tqdm import tqdm
from PIL import Image

from .models import get_model, BaseVLMModel
from .datasets import get_dataset, BaseDataset, DataSample

# Set up logging
logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Single prediction result"""
    sample_idx: int
    question: str
    choices: List[str]
    ground_truth: str
    prediction: str
    raw_response: str
    is_correct: bool
    dataset_name: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    inference_time: Optional[float] = None


@dataclass
class EvaluationResults:
    """Evaluation results for a dataset"""
    dataset_name: str
    total_samples: int
    correct_predictions: int
    accuracy: float
    predictions: List[PredictionResult]
    category_results: Optional[Dict[str, Dict[str, Any]]] = None
    inference_time: Optional[float] = None
    model_name: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)
    
    def save(self, output_path: str):
        """Save results to file"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save detailed results as JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        
        # Save predictions as JSONL
        jsonl_path = output_path.with_suffix('.jsonl')
        with open(jsonl_path, 'w', encoding='utf-8') as f:
            for pred in self.predictions:
                f.write(json.dumps(asdict(pred), ensure_ascii=False) + '\n')
        
        # Save summary
        summary_path = output_path.parent / f"{output_path.stem}_summary.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(f"Dataset: {self.dataset_name}\n")
            f.write(f"Model: {self.model_name}\n")
            f.write(f"Total Samples: {self.total_samples}\n")
            f.write(f"Correct: {self.correct_predictions}\n")
            f.write(f"Accuracy: {self.accuracy:.4f}\n")
            
            if self.category_results:
                f.write("\nCategory Results:\n")
                for category, results in self.category_results.items():
                    f.write(f"  {category}: {results['accuracy']:.4f} "
                           f"({results['correct']}/{results['total']})\n")


class PredictionPipeline:
    """Unified pipeline for model predictions"""
    
    def __init__(
        self,
        model: Optional[BaseVLMModel] = None,
        model_type: Optional[str] = None,
        model_name: Optional[str] = None,
        device: str = 'cuda',
        ocr_mode: Optional[str] = None,
        ocr_confidence: float = 0.5,
        dataset_type: Optional[str] = None,
        **model_kwargs
    ):
        # Model initialization
        if model is None:
            if model_type is None:
                raise ValueError("Either model or model_type must be provided")
            
            self.model = get_model(
                model_type=model_type,
                model_name=model_name,
                device=device,
                **model_kwargs
            )
        else:
            self.model = model
        
        self.model_name = model_name or (self.model.config.model_name if hasattr(self.model, 'config') else 'unknown')

        # OCR processor initialization
        self.ocr_mode = ocr_mode
        self.ocr_processor = None
        self.dataset_type = dataset_type

        if ocr_mode:
            from core.ocr import get_ocr_processor

            ocr_kwargs = {
                'confidence': ocr_confidence,
                'gpu': (device == 'cuda'),
                'dataset_type': dataset_type,  # Pass dataset type to OCR processor
                **model_kwargs
            }

            # V2 and V3 both require model
            if ocr_mode in ['ocr_v2', 'ocr_v3']:
                # Try to get raw model/processor (for Qwen)
                if hasattr(self.model, 'model') and hasattr(self.model, 'processor') and \
                   self.model.model is not None and self.model.processor is not None:
                    # Use raw Transformers components
                    ocr_kwargs['model'] = self.model.model
                    ocr_kwargs['processor'] = self.model.processor
                else:
                    # Use wrapped VLM model (for InternLM, Pixtral, GPT-5, etc.)
                    ocr_kwargs['vlm_model'] = self.model

                # Add MathVista-specific prompts if dataset_type is mathvista
                if dataset_type == 'mathvista':
                    if ocr_mode == 'ocr_v2':
                        # OCR V2: Two-step (extract then answer)
                        ocr_kwargs['ocr_system_prompt'] = (
                            "You are an Optical Character Recognition (OCR) model. Your task is to extract all readable text from the provided image.\n\n"
                            "Instructions:\n"
                            "1. Identify and transcribe all visible text exactly as it appears, including numbers, punctuation, and symbols.\n"
                            "2. Preserve line breaks and spacing whenever possible.\n"
                            "3. For structured content (tables, forms, equations, lists), format using simple text notation:\n"
                            "   - Tables: use tabs or | separators between columns\n"
                            "   - Lists: use bullet points (-) or numbers\n"
                            "   - Equations: reproduce mathematical symbols faithfully\n"
                            "4. If a word or section is unclear, write [illegible] in its place.\n"
                            "5. Do not interpret, summarize, or translate the text—transcribe it exactly as shown."
                        )
                    elif ocr_mode == 'ocr_v3':
                        # OCR V3: End-to-end (extract and answer in one step)
                        ocr_kwargs['system_prompt'] = (
                            "You are an Optical Character Recognition (OCR) model and an expert at solving math problems. "
                            "Your task involves two steps:\n"
                            "1. Extract all readable text from the provided image, including the question and any options.\n"
                            "2. Then solve the problem based on the extracted content.\n\n"
                            "OCR Instructions:\n"
                            "- Identify and transcribe all visible text exactly as it appears, including numbers, punctuation, and symbols.\n"
                            "- Preserve line breaks and spacing whenever possible.\n"
                            "- For structured content (tables, forms, equations, lists), format using simple text notation.\n"
                            "- If a word or section is unclear, write [illegible] in its place.\n"
                            "- Do not interpret, summarize, or translate the text—transcribe it exactly as shown."
                        )
                        ocr_kwargs['user_prompt'] = (
                            "Please first extract all text from this image using your OCR capability, "
                            "then solve the problem based on the extracted content. "
                            "Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."
                        )

            self.ocr_processor = get_ocr_processor(
                mode=ocr_mode,
                **ocr_kwargs
            )
            logger.info(f"OCR processor initialized: mode={ocr_mode}, dataset_type={dataset_type}")
            logger.info(f"OCR processor type: {type(self.ocr_processor).__name__}")

    def predict_sample(
        self,
        sample: DataSample,
        prompt_style: str = 'default',
        max_new_tokens: int = 512,
        dataset: Optional[BaseDataset] = None,
        **kwargs
    ) -> PredictionResult:
        """Predict on a single sample"""
        start_time = time.time()

        ocr_metadata = None

        # OCR mode processing
        if self.ocr_mode:
            # OCR mode is requested, validate we can perform OCR
            if not self.ocr_processor:
                raise RuntimeError(
                    f"OCR mode '{self.ocr_mode}' is requested but OCR processor is not initialized. "
                    "This is likely a bug in the pipeline setup."
                )

            if not sample.image_path:
                raise ValueError(
                    f"OCR mode '{self.ocr_mode}' is requested but sample {sample.idx} has no image_path. "
                    f"OCR requires images. Sample: {sample.question[:100]}"
                )

            logger.info(f"[OCR {self.ocr_mode.upper()}] Processing sample {sample.idx} with image: {sample.image_path}")

            # Use OCR for extraction/processing
            ocr_result = self.ocr_processor.process(
                image_path=sample.image_path,
                question=sample.question,
                choices=sample.choices
            )

            # OCR success, process based on mode
            if self.ocr_mode == 'ocr_v3':
                # V3: End-to-end, already has answer
                raw_response = ocr_result.metadata.get('model_response', '')
                logger.info(f"[OCR V3] End-to-end processing complete for sample {sample.idx}")
                ocr_metadata = {
                    'ocr_mode': 'ocr_v3',
                    'one_step': True
                }
            else:
                # V1/V2: Need to reason based on extracted text
                if self.ocr_mode == 'ocr_v2':
                    logger.info(f"[OCR V2] Extracted text length: {len(ocr_result.extracted_text) if ocr_result.extracted_text else 0} chars")
                elif self.ocr_mode == 'ocr_v1':
                    logger.info(f"[OCR V1] Extracted text length: {len(ocr_result.extracted_text) if ocr_result.extracted_text else 0} chars, confidence: {ocr_result.confidence:.2f}")

                text = self.ocr_processor.build_prompt(
                    ocr_result=ocr_result,
                    question=sample.question,
                    choices=sample.choices
                )
                image = None  # OCR mode doesn't pass image

                # Call model for reasoning
                logger.info(f"[OCR {self.ocr_mode.upper()}] Generating answer from extracted text for sample {sample.idx}")
                raw_response = self.model.generate(
                    text=text,
                    image=image,
                    max_new_tokens=max_new_tokens,
                    **kwargs
                )

                ocr_metadata = {
                    'ocr_mode': self.ocr_mode,
                    'extracted_text': ocr_result.extracted_text,
                    'ocr_confidence': ocr_result.confidence
                }

        else:
            # Standard mode (non-OCR)
            if dataset and hasattr(dataset, 'format_prompt'):
                formatted = dataset.format_prompt(sample, prompt_style)
                text = formatted.get('text')
                image = formatted.get('image')
            else:
                # Fallback logic
                data_type = None
                if dataset and hasattr(dataset, 'config'):
                    data_type = getattr(dataset.config, 'data_type', None)
                
                if data_type is None:
                    data_type = 'image' if sample.image_path else 'text'
                
                if data_type == 'text':
                    image = None
                    text = self._format_text_question(sample, prompt_style)
                elif data_type == 'image' and sample.image_path:
                    image = Image.open(sample.image_path) if isinstance(sample.image_path, str) else sample.image_path
                    text = None
                elif data_type == 'mixed' and sample.image_path:
                    image = Image.open(sample.image_path) if isinstance(sample.image_path, str) else sample.image_path
                    instruction = f"""Please answer the following question based on the provided image and provide your final answer in curly braces {{}}.

    **Question:** {sample.question}"""
                    text = instruction
                else:
                    if sample.image_path:
                        image = Image.open(sample.image_path) if isinstance(sample.image_path, str) else sample.image_path
                        text = None if data_type == 'image' else self._format_text_question(sample, prompt_style)
                    else:
                        image = None
                        text = self._format_text_question(sample, prompt_style)

            # Generate response
            raw_response = self.model.generate(
                text=text,
                image=image,
                max_new_tokens=max_new_tokens,
                **kwargs
            )

        # Extract prediction
        if raw_response:
            prediction = self.model.extract_answer(raw_response, choices=sample.choices)
        else:
            prediction = None
        
        # Check correctness
        if sample.choices and len(sample.choices) > 0:
            ground_truth = sample.get_answer_letter()
            is_correct = prediction == ground_truth if prediction and ground_truth else False
        else:
            ground_truth = str(sample.answer) if sample.answer is not None else None
            is_correct = False

        inference_time = time.time() - start_time

        # Merge metadata
        result_metadata = sample.metadata.copy() if sample.metadata else {}
        if ocr_metadata:
            result_metadata.update(ocr_metadata)
        
        return PredictionResult(
            sample_idx=sample.idx,
            question=sample.question[:200] + '...' if len(sample.question) > 200 else sample.question,
            choices=sample.choices,
            ground_truth=ground_truth,
            prediction=prediction,
            raw_response=raw_response or '',
            is_correct=is_correct,
            dataset_name=sample.dataset_name,
            metadata=result_metadata,
            inference_time=inference_time
        )
    
    def _format_text_question(self, sample: DataSample, prompt_style: str) -> str:
        """Format text question with choices (for multiple choice) or without (for code generation)"""
        # Check if this is a code generation task (no choices) or multiple choice task
        if not sample.choices or len(sample.choices) == 0:
            # Code generation task (like HumanEval) - just return the question/prompt
            return sample.question

        # Multiple choice task
        if prompt_style == 'cot':
            prompt = f"""Please think step by step and answer the following multiple choice question.

Question: {sample.question}

Choices:
A. {sample.choices[0]}
B. {sample.choices[1]}
C. {sample.choices[2]}
D. {sample.choices[3]}

Let's think step by step:"""
        else:  # default
            prompt = f"""Answer the following multiple choice question. Respond with just the letter of the correct answer (A, B, C, or D).

Question: {sample.question}

Choices:
A. {sample.choices[0]}
B. {sample.choices[1]}
C. {sample.choices[2]}
D. {sample.choices[3]}

Answer:"""

        return prompt
    
    def evaluate_dataset(
        self,
        dataset: BaseDataset,
        prompt_style: str = 'default',
        max_new_tokens: int = 512,
        show_progress: bool = True,
        **kwargs
    ) -> EvaluationResults:
        """
        Evaluate model on entire dataset

        Args:
            dataset: Dataset to evaluate
            prompt_style: Prompting style ('default', 'cot')
            max_new_tokens: Maximum tokens to generate
            show_progress: Show progress bar
            **kwargs: Additional generation parameters

        Returns:
            Evaluation results
        """
        predictions = []
        correct_count = 0
        total_time = 0

        # Create progress bar
        iterator = tqdm(dataset, desc="Evaluating", disable=not show_progress)

        for sample in iterator:
            # Predict on sample
            result = self.predict_sample(
                sample,
                prompt_style=prompt_style,
                max_new_tokens=max_new_tokens,
                dataset=dataset,
                **kwargs
            )
            
            predictions.append(result)
            
            if result.is_correct:
                correct_count += 1
            
            total_time += result.inference_time
            
            # Update progress bar
            if show_progress:
                accuracy = correct_count / len(predictions)
                iterator.set_postfix({'accuracy': f'{accuracy:.4f}'})
        
        # Calculate overall accuracy
        total_samples = len(predictions)
        accuracy = correct_count / total_samples if total_samples > 0 else 0
        
        # Calculate category results if available
        category_results = None
        if hasattr(dataset, 'get_category_statistics'):
            category_results = self._calculate_category_results(predictions)
        
        return EvaluationResults(
            dataset_name=getattr(dataset, 'dataset_name', 'unknown'),
            total_samples=total_samples,
            correct_predictions=correct_count,
            accuracy=accuracy,
            predictions=predictions,
            category_results=category_results,
            inference_time=total_time,
            model_name=self.model_name
        )
    
    def _calculate_category_results(
        self, 
        predictions: List[PredictionResult]
    ) -> Dict[str, Dict[str, Any]]:
        """Calculate results by category"""
        category_results = {}
        
        for pred in predictions:
            if pred.metadata and 'category' in pred.metadata:
                category = pred.metadata['category']
                
                if category not in category_results:
                    category_results[category] = {
                        'total': 0,
                        'correct': 0,
                        'accuracy': 0
                    }
                
                category_results[category]['total'] += 1
                if pred.is_correct:
                    category_results[category]['correct'] += 1
        
        # Calculate accuracies
        for category in category_results:
            stats = category_results[category]
            stats['accuracy'] = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
        
        return category_results
    
    def batch_evaluate(
        self,
        dataset: BaseDataset,
        batch_size: int = 4,
        prompt_style: str = 'default',
        max_new_tokens: int = 512,
        show_progress: bool = True,
        **kwargs
    ) -> EvaluationResults:
        """
        Evaluate with batched inference (if supported by model)
        
        Args:
            dataset: Dataset to evaluate
            batch_size: Batch size for inference
            prompt_style: Prompting style
            max_new_tokens: Maximum tokens to generate
            show_progress: Show progress bar
            **kwargs: Additional generation parameters
        
        Returns:
            Evaluation results
        """
        predictions = []
        correct_count = 0
        total_time = 0
        
        num_batches = dataset.get_num_batches()
        iterator = tqdm(range(num_batches), desc="Evaluating batches", disable=not show_progress)
        
        for batch_idx in iterator:
            batch_samples = dataset.get_batch(batch_idx)
            
            # Prepare batch inputs
            batch_inputs = []
            for sample in batch_samples:
                # Check if dataset has its own format_prompt method
                if hasattr(dataset, 'format_prompt'):
                    # Use dataset-specific formatting
                    formatted = dataset.format_prompt(sample, prompt_style)
                    text = formatted.get('text')
                    image = formatted.get('image')
                else:
                    # Fallback to generic formatting
                    data_type = getattr(dataset.config, 'data_type', None) if hasattr(dataset, 'config') else None

                    if data_type == 'text':
                        image = None
                        text = self._format_text_question(sample, prompt_style)
                    elif data_type == 'image' and sample.image_path:
                        image = Image.open(sample.image_path)
                        text = None
                    elif data_type == 'mixed' and sample.image_path:
                        image = Image.open(sample.image_path)
                        instruction = f"""Please answer the following question based on the provided image and provide your final answer in curly braces {{}}.

**Question:** {sample.question}"""
                        text = instruction
                    else:
                        # Fallback
                        if sample.image_path:
                            image = Image.open(sample.image_path)
                            text = None if data_type == 'image' else self._format_text_question(sample, prompt_style)
                        else:
                            image = None
                            text = self._format_text_question(sample, prompt_style)

                batch_inputs.append({'text': text, 'image': image})
            
            # Batch generate
            start_time = time.time()
            responses = self.model.batch_generate(
                batch_inputs,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                **kwargs
            )
            batch_time = time.time() - start_time
            
            # Process results
            for sample, response in zip(batch_samples, responses):
                if response:
                    prediction = self.model.extract_answer(response, choices=sample.choices)
                else:
                    prediction = None

                # Check correctness - handle both multiple choice and free-form answers
                if sample.choices and len(sample.choices) > 0:
                    # Multiple choice question
                    ground_truth = sample.get_answer_letter()
                    is_correct = prediction == ground_truth if prediction and ground_truth else False
                else:
                    # Free-form question (MathVista style)
                    ground_truth = str(sample.answer) if sample.answer is not None else None
                    # For free-form, we'll let the dataset-specific evaluation handle correctness
                    # Set to False here, will be corrected in compute_mathvista_metrics
                    is_correct = False
                
                if is_correct:
                    correct_count += 1
                
                result = PredictionResult(
                    sample_idx=sample.idx,
                    question=sample.question[:200] + '...' if len(sample.question) > 200 else sample.question,
                    choices=sample.choices,
                    ground_truth=ground_truth,
                    prediction=prediction,
                    raw_response=response or '',
                    is_correct=is_correct,
                    dataset_name=sample.dataset_name,
                    metadata=sample.metadata,
                    inference_time=batch_time / len(batch_samples)
                )
                predictions.append(result)
            
            total_time += batch_time
            
            # Update progress
            if show_progress:
                accuracy = correct_count / len(predictions)
                iterator.set_postfix({'accuracy': f'{accuracy:.4f}'})
        
        # Calculate final results
        total_samples = len(predictions)
        accuracy = correct_count / total_samples if total_samples > 0 else 0
        
        category_results = None
        if hasattr(dataset, 'get_category_statistics'):
            category_results = self._calculate_category_results(predictions)
        
        return EvaluationResults(
            dataset_name=getattr(dataset, 'dataset_name', 'unknown'),
            total_samples=total_samples,
            correct_predictions=correct_count,
            accuracy=accuracy,
            predictions=predictions,
            category_results=category_results,
            inference_time=total_time,
            model_name=self.model_name
        )