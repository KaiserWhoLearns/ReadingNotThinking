#!/usr/bin/env python3
"""
Phase 1: Open Coding

This module implements the Open Coding phase of the Grounded Theory-based error analysis.

Input: A list of .jsonl files containing evaluation results
Output: A table of proposed error labels (30-80 labels) with descriptions and examples

The agent:
1. Reads incorrect predictions from input files
2. Analyzes each failure to generate a description
3. Proposes candidate error labels
4. Maintains running codes (30-80 labels)
5. Outputs a summary table with labels, descriptions, examples, and percentages
"""

import json
import os
import argparse
import random
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from collections import defaultdict
from pathlib import Path

# Optional imports for different backends
try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


@dataclass
class ErrorInstance:
    """Represents a single error instance from the evaluation data."""
    sample_idx: int
    question: str
    choices: List[str]
    ground_truth: str  # Gold answer (letter like "A", "B", etc.)
    raw_response: str  # Raw model response
    metadata: Dict[str, Any]
    source_file: str

    def to_analysis_prompt(self) -> str:
        """Format the error instance for analysis."""
        choices_str = "\n".join([f"  {chr(65+i)}. {c}" for i, c in enumerate(self.choices)])
        return f"""Question: {self.question}

Choices:
{choices_str}

Correct Answer: {self.ground_truth}
Model's Raw Response: {self.raw_response}

Metadata:
- Subject: {self.metadata.get('subject', 'N/A')}
- Difficulty: {self.metadata.get('difficulty', 'N/A')}
- Source: {self.metadata.get('source', 'N/A')}"""


@dataclass
class ErrorCode:
    """Represents an error code/label."""
    code_id: str
    label: str
    description: str
    examples: List[Dict[str, Any]] = field(default_factory=list)
    count: int = 0

    def add_example(self, instance: ErrorInstance, analysis: str):
        """Add an example instance to this error code."""
        if len(self.examples) < 3:  # Keep up to 3 examples
            self.examples.append({
                "sample_idx": instance.sample_idx,
                "question_preview": instance.question[:100] + "..." if len(instance.question) > 100 else instance.question,
                "ground_truth": instance.ground_truth,
                "raw_response": instance.raw_response,
                "analysis": analysis,
                "source_file": instance.source_file
            })
        self.count += 1


class OpenCodingAgent:
    """Agent for performing open coding on error instances."""

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-sonnet-4-20250514",
                 backend: str = "anthropic"):
        """
        Initialize the agent.

        Args:
            api_key: API key (optional, will use environment variable if not provided)
            model: Model name to use
            backend: "anthropic" for Claude, "openai" for GPT/Codex models
        """
        self.backend = backend
        self.model = model
        self.error_codes: Dict[str, ErrorCode] = {}
        self.processed_instances: List[Dict] = []

        if backend == "anthropic":
            if not HAS_ANTHROPIC:
                raise ImportError("anthropic package not installed. Install with: pip install anthropic")
            self.client = anthropic.Anthropic(api_key=api_key)
        elif backend == "openai":
            if not HAS_OPENAI:
                raise ImportError("openai package not installed. Install with: pip install openai")
            self.client = openai.OpenAI(api_key=api_key)
        else:
            raise ValueError(f"Unknown backend: {backend}. Use 'anthropic' or 'openai'")

    def _call_llm(self, prompt: str) -> str:
        """Call the LLM with the given prompt and return the response text."""
        if self.backend == "anthropic":
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text
        elif self.backend == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                max_completion_tokens=1024,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content

    def _extract_ground_truth(self, record: Dict[str, Any]) -> str:
        """Extract ground truth from a record, handling different field names and types.

        Field name priority: 'ground_truth' > 'answer'
        Type handling:
        - If integer, converts to letter (0 -> "A", 1 -> "B", etc.) for multiple choice
        - If string, uses as-is
        """
        # Try 'ground_truth' first, then 'answer'
        gt = record.get('ground_truth')
        if gt is None:
            gt = record.get('answer', '')

        # Convert integer index to letter for multiple choice questions
        if isinstance(gt, int):
            gt = chr(65 + gt)  # 0 -> "A", 1 -> "B", etc.
        else:
            gt = str(gt) if gt is not None else ''

        return gt

    def _extract_raw_response(self, record: Dict[str, Any]) -> str:
        """Extract raw response/prediction from a record.

        Field name priority: 'raw_response' > 'response' > 'prediction'
        """
        raw = record.get('raw_response')
        if raw is None:
            raw = record.get('response')
        if raw is None:
            raw = record.get('prediction', '')
        return str(raw) if raw is not None else ''

    def load_errors_from_files(self, file_paths: List[str]) -> List[ErrorInstance]:
        """Load all incorrect predictions from input files.

        Supports two file formats:
        1. JSON files with 'results' or 'predictions' array (new schema)
        2. JSONL files with one record per line (legacy schema)

        Ground truth field names (in priority order): 'ground_truth', 'answer'
        Raw response field names (in priority order): 'raw_response', 'response', 'prediction'
        """
        errors = []
        for file_path in file_paths:
            with open(file_path, 'r') as f:
                content = f.read().strip()

            # Try to parse as JSON first (new schema)
            try:
                data = json.loads(content)
                # Check if it's a wrapper object with results/predictions array
                if isinstance(data, dict):
                    records = data.get('results') or data.get('predictions') or []
                elif isinstance(data, list):
                    records = data
                else:
                    records = []

                for record in records:
                    if not record.get('is_correct', True):
                        errors.append(ErrorInstance(
                            sample_idx=record.get('sample_idx', record.get('idx', -1)),
                            question=record.get('question', ''),
                            choices=record.get('choices', []),
                            ground_truth=self._extract_ground_truth(record),
                            raw_response=self._extract_raw_response(record),
                            metadata=record.get('metadata', {}),
                            source_file=os.path.basename(file_path)
                        ))
            except json.JSONDecodeError:
                # Fall back to JSONL format (legacy schema)
                for line in content.split('\n'):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line.strip())
                        if not record.get('is_correct', True):
                            errors.append(ErrorInstance(
                                sample_idx=record.get('sample_idx', record.get('idx', -1)),
                                question=record.get('question', ''),
                                choices=record.get('choices', []),
                                ground_truth=self._extract_ground_truth(record),
                                raw_response=self._extract_raw_response(record),
                                metadata=record.get('metadata', {}),
                                source_file=os.path.basename(file_path)
                            ))
                    except json.JSONDecodeError:
                        continue
        return errors

    def analyze_single_error(self, instance: ErrorInstance, existing_codes: List[str]) -> Dict[str, Any]:
        """Analyze a single error instance and propose/assign error codes."""

        existing_codes_str = "\n".join([f"- {code}" for code in existing_codes]) if existing_codes else "None yet"

        prompt = f"""You are an expert error analyst for machine learning model evaluation. Analyze the following incorrect prediction and categorize the error.

{instance.to_analysis_prompt()}

EXISTING ERROR CODES:
{existing_codes_str}

TASK:
1. Analyze why the model made this mistake (compare the raw response to the correct answer)
2. Provide a brief failure description (1-2 sentences)
3. Either assign to an EXISTING error code OR propose a NEW error code if none fit

Guidelines for error codes:
- Error codes should be specific enough to be actionable but general enough to cover multiple instances
- Examples of good error codes: "Misunderstands causation vs correlation", "Calculation error in multi-step problem", "Confuses similar concepts", "Misinterprets negation", "Incomplete reasoning chain"
- Aim for 30-80 total unique codes across all data

Respond in JSON format:
{{
    "failure_description": "Brief description of what went wrong",
    "error_code": "The error code label (existing or new)",
    "is_new_code": true/false,
    "code_description": "If new code, provide a description. Otherwise, leave empty.",
    "confidence": "high/medium/low",
    "reasoning": "Brief explanation of your categorization"
}}"""

        response_text = self._call_llm(prompt)
        # Extract JSON from response
        try:
            # Find JSON in response
            start = response_text.find('{')
            end = response_text.rfind('}') + 1
            json_str = response_text[start:end]
            result = json.loads(json_str)
            return result
        except (json.JSONDecodeError, ValueError):
            return {
                "failure_description": "Unable to parse analysis",
                "error_code": "parsing_error",
                "is_new_code": True,
                "code_description": "Error during analysis parsing",
                "confidence": "low",
                "reasoning": response_text
            }

    def run_open_coding(self, file_paths: List[str], batch_size: int = 10,
                        max_samples: Optional[int] = None,
                        progress_callback=None, seed: Optional[int] = None,
                        holdout: int = 0, output_dir: Optional[str] = None) -> Dict[str, ErrorCode]:
        """Run open coding on all error instances.

        Args:
            holdout: Number of samples to hold out for validation (saved as separate JSONL).
                     These are taken from the END of the shuffled list, after max_samples is applied.
        """

        print(f"Loading errors from {len(file_paths)} files...")
        errors = self.load_errors_from_files(file_paths)

        # Shuffle errors to ensure random sampling across all files/benchmarks
        if seed is not None:
            random.seed(seed)
        random.shuffle(errors)
        print(f"Loaded {len(errors)} total errors (shuffled)")

        if max_samples:
            errors = errors[:max_samples]

        # Split off holdout set for Phase 2 validation
        holdout_errors = []
        if holdout > 0 and len(errors) > holdout:
            holdout_errors = errors[-holdout:]
            errors = errors[:-holdout]
            print(f"Split: {len(errors)} for training, {len(holdout_errors)} held out for validation")

            # Save holdout set as JSONL for Phase 2
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                holdout_path = os.path.join(output_dir, "holdout_validation.jsonl")
                with open(holdout_path, 'w') as f:
                    for instance in holdout_errors:
                        # Convert to dict format matching expected schema
                        record = {
                            "sample_idx": instance.sample_idx,
                            "question": instance.question,
                            "choices": instance.choices,
                            "ground_truth": instance.ground_truth,
                            "raw_response": instance.raw_response,
                            "metadata": instance.metadata,
                            "source_file": instance.source_file,
                            "is_correct": False  # All are errors
                        }
                        f.write(json.dumps(record) + "\n")
                print(f"Saved holdout set to {holdout_path}")

        print(f"Analyzing {len(errors)} incorrect predictions")

        for i, instance in enumerate(errors):
            if progress_callback:
                progress_callback(i, len(errors))
            else:
                print(f"Processing {i+1}/{len(errors)}...", end='\r')

            # Get existing code labels
            existing_codes = list(self.error_codes.keys())

            # Analyze the error
            analysis = self.analyze_single_error(instance, existing_codes)

            error_code = analysis.get('error_code', 'unknown')

            # Add or update error code
            if error_code not in self.error_codes:
                self.error_codes[error_code] = ErrorCode(
                    code_id=f"EC{len(self.error_codes)+1:03d}",
                    label=error_code,
                    description=analysis.get('code_description', '') or analysis.get('failure_description', '')
                )

            # Add this instance as an example
            self.error_codes[error_code].add_example(
                instance,
                analysis.get('failure_description', '')
            )

            # Track processed instance
            self.processed_instances.append({
                "instance": asdict(instance),
                "analysis": analysis
            })

        print(f"\nCompleted! Generated {len(self.error_codes)} error codes")
        return self.error_codes

    def generate_summary_table(self, output_format: str = "markdown") -> str:
        """Generate a summary table of error codes."""

        # Sort by count (descending)
        sorted_codes = sorted(self.error_codes.values(), key=lambda x: x.count, reverse=True)
        total_errors = sum(code.count for code in sorted_codes)

        if output_format == "markdown":
            lines = ["# Error Analysis Summary - Phase 1: Open Coding\n"]
            lines.append(f"Total errors analyzed: {total_errors}")
            lines.append(f"Total error codes identified: {len(sorted_codes)}\n")
            lines.append("| Error Label | Description | Examples | Count | Percentage |")
            lines.append("|-------------|-------------|----------|-------|------------|")

            for code in sorted_codes:
                examples_str = "; ".join([ex['question_preview'][:50] + "..." for ex in code.examples[:2]])
                percentage = (code.count / total_errors * 100) if total_errors > 0 else 0
                lines.append(f"| {code.label} | {code.description[:80]}{'...' if len(code.description) > 80 else ''} | {examples_str[:100]} | {code.count} | {percentage:.1f}% |")

            return "\n".join(lines)

        elif output_format == "json":
            return json.dumps({
                "total_errors": total_errors,
                "total_codes": len(sorted_codes),
                "codes": [asdict(code) for code in sorted_codes]
            }, indent=2)

        else:
            raise ValueError(f"Unknown output format: {output_format}")

    def save_results(self, output_dir: str, prefix: str = "phase1"):
        """Save all results to files."""
        os.makedirs(output_dir, exist_ok=True)

        # Save summary table (markdown)
        with open(os.path.join(output_dir, f"{prefix}_summary.md"), 'w') as f:
            f.write(self.generate_summary_table("markdown"))

        # Save detailed results (JSON)
        with open(os.path.join(output_dir, f"{prefix}_codes.json"), 'w') as f:
            f.write(self.generate_summary_table("json"))

        # Save all processed instances with their analyses
        with open(os.path.join(output_dir, f"{prefix}_instances.jsonl"), 'w') as f:
            for item in self.processed_instances:
                f.write(json.dumps(item) + "\n")

        print(f"Results saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Phase 1: Open Coding for Error Analysis")
    parser.add_argument("input_files", nargs="+", help="Input .jsonl files to analyze")
    parser.add_argument("--output-dir", "-o", default="./output/error_analysis",
                        help="Output directory for results")
    parser.add_argument("--max-samples", "-n", type=int, default=None,
                        help="Maximum number of samples to analyze (for testing)")
    parser.add_argument("--model", "-m", default=None,
                        help="Model to use (default: claude-sonnet-4-20250514 for anthropic, gpt-5.2 for openai)")
    parser.add_argument("--backend", "-b", default="openai", choices=["anthropic", "openai"],
                        help="LLM backend to use: 'anthropic' for Claude, 'openai' for GPT/Codex (default: openai)")
    parser.add_argument("--prefix", "-p", default="phase1",
                        help="Prefix for output files")
    parser.add_argument("--seed", "-s", type=int, default=42,
                        help="Random seed for shuffling errors (default: 42)")
    parser.add_argument("--holdout", type=int, default=0,
                        help="Number of samples to hold out for Phase 2 validation (default: 0)")

    args = parser.parse_args()

    # Set default model based on backend
    if args.model is None:
        args.model = "claude-sonnet-4-20250514" if args.backend == "anthropic" else "gpt-5.2"

    # Validate input files
    for f in args.input_files:
        if not os.path.exists(f):
            print(f"Error: File not found: {f}")
            return 1

    # Run open coding
    agent = OpenCodingAgent(model=args.model, backend=args.backend)
    agent.run_open_coding(args.input_files, max_samples=args.max_samples, seed=args.seed,
                          holdout=args.holdout, output_dir=args.output_dir)
    agent.save_results(args.output_dir, args.prefix)

    # Print summary
    print("\n" + "="*80)
    print(agent.generate_summary_table("markdown"))

    return 0


if __name__ == "__main__":
    exit(main())
