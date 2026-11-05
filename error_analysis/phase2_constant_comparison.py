#!/usr/bin/env python3
"""
Phase 2: Constant Comparison (Semantic Stabilization)

This module implements the Constant Comparison phase of the Grounded Theory-based error analysis.

Input:
- Output from Phase 1 (existing error codes)
- A new .jsonl file to analyze

Process:
- For each new instance, the agent proposes to add or merge codes
- Human decides whether to approve each change
- Continues until saturation criterion is met (no new codes for ~30-50 consecutive cases)

Output:
- Refined error codes table (~10 final error types)
- Updated descriptions and examples
"""

import json
import os
import argparse
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
from collections import defaultdict
from pathlib import Path
from enum import Enum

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


class ChangeType(Enum):
    NO_CHANGE = "no_change"
    NEW_CODE = "new_code"
    MERGE_CODES = "merge_codes"
    UPDATE_DESCRIPTION = "update_description"


@dataclass
class ErrorCode:
    """Represents an error code/label."""
    code_id: str
    label: str
    description: str
    examples: List[Dict[str, Any]] = field(default_factory=list)
    count: int = 0
    merged_from: List[str] = field(default_factory=list)

    def add_example(self, example: Dict[str, Any]):
        """Add an example instance to this error code."""
        if len(self.examples) < 5:  # Keep up to 5 examples
            self.examples.append(example)
        self.count += 1

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class ProposedChange:
    """Represents a proposed change to the error code set."""
    change_type: ChangeType
    error_code: str
    description: str
    reasoning: str
    instance_info: Dict[str, Any]
    merge_targets: List[str] = field(default_factory=list)  # For merge operations
    new_description: str = ""  # For description updates


class ConstantComparisonAgent:
    """Agent for performing constant comparison with human-in-the-loop."""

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
        self.change_history: List[Dict] = []
        self.consecutive_no_changes = 0
        self.saturation_threshold = 30  # No new codes for this many instances = saturation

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

    def load_phase1_results(self, phase1_codes_path: str):
        """Load existing error codes from Phase 1 output."""
        with open(phase1_codes_path, 'r') as f:
            data = json.load(f)

        for code_data in data.get('codes', []):
            code = ErrorCode(
                code_id=code_data['code_id'],
                label=code_data['label'],
                description=code_data['description'],
                examples=code_data.get('examples', []),
                count=code_data.get('count', 0)
            )
            self.error_codes[code.label] = code

        print(f"Loaded {len(self.error_codes)} error codes from Phase 1")

    def load_new_errors(self, file_path: str) -> List[Dict]:
        """Load new error instances from a file."""
        errors = []
        with open(file_path, 'r') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    if not data.get('is_correct', True):
                        errors.append(data)
                except json.JSONDecodeError:
                    continue
        return errors

    def format_existing_codes(self) -> str:
        """Format existing codes for the prompt."""
        lines = []
        sorted_codes = sorted(self.error_codes.values(), key=lambda x: x.count, reverse=True)
        for code in sorted_codes:
            lines.append(f"- {code.label} (count: {code.count}): {code.description}")
        return "\n".join(lines)

    def analyze_for_comparison(self, instance: Dict) -> ProposedChange:
        """Analyze an instance and propose changes to the code set."""

        choices_str = "\n".join([f"  {chr(65+i)}. {c}" for i, c in enumerate(instance.get('choices', []))])
        existing_codes_str = self.format_existing_codes()

        prompt = f"""You are an expert error analyst performing constant comparison for semantic stabilization.

CURRENT ERROR CODES:
{existing_codes_str}

NEW ERROR INSTANCE:
Question: {instance.get('question', 'N/A')}

Choices:
{choices_str}

Correct Answer: {instance.get('ground_truth', 'N/A')}
Model's Prediction: {instance.get('prediction', 'N/A')}
Model's Raw Response: {instance.get('raw_response', 'N/A')}

Metadata:
- Subject: {instance.get('metadata', {}).get('subject', 'N/A')}
- Difficulty: {instance.get('metadata', {}).get('difficulty', 'N/A')}

TASK:
Analyze this error and determine the appropriate action (in order of preference):

1. PROPOSE MERGE (HIGHEST PRIORITY) - Actively look for codes that can be merged. If you see two or more codes with similar underlying failure modes, overlapping descriptions, or related causes, propose merging them. The goal is to consolidate the codebook from Phase 1 down to ~30-40 generalizable codes.
2. ASSIGN TO EXISTING CODE - If the error fits an existing code reasonably well. Be flexible—use existing codes even if not a perfect match.
3. UPDATE DESCRIPTION - If an existing code's description should be broadened to cover more cases.
4. PROPOSE NEW CODE (LAST RESORT) - Only if no existing code can reasonably cover this error AND the new code would be GENERALIZABLE.

CRITICAL GUIDELINES FOR MERGING:
- This is Phase 2 (consolidation phase). Your PRIMARY job is to identify merge opportunities to reduce the number of codes.
- Merge codes that share the same ROOT CAUSE even if they differ in surface details
- Merge codes that describe related failure types (e.g., "Calculation error" + "Arithmetic mistake" → "Mathematical computation error")
- Merge codes with significant overlap in their descriptions or examples
- When in doubt, merge into a broader category rather than keeping separate fine-grained codes

GUIDELINES FOR NEW CODES:
- Error codes must be GENERALIZABLE—they should describe broad failure TYPES applicable to many instances
- BAD (too specific): "Misunderstands photosynthesis", "Confuses French Revolution dates", "Wrong protein function"
- GOOD (generalizable): "Domain knowledge gap", "Factual recall error", "Reasoning chain incomplete", "Format/extraction error"
- Only propose a new code if it would apply across different subjects and question types

Respond in JSON format:
{{
    "action": "assign_existing" | "propose_new" | "propose_merge" | "update_description",
    "error_code": "The error code to assign (existing or proposed new)",
    "description": "Description for new code or updated description",
    "merge_targets": ["code1", "code2"],  // Only for propose_merge
    "reasoning": "Brief explanation of your decision",
    "failure_analysis": "What went wrong in this specific instance"
}}"""

        response_text = self._call_llm(prompt)
        try:
            start = response_text.find('{')
            end = response_text.rfind('}') + 1
            result = json.loads(response_text[start:end])

            action = result.get('action', 'assign_existing')
            change_type = {
                'assign_existing': ChangeType.NO_CHANGE,
                'propose_new': ChangeType.NEW_CODE,
                'propose_merge': ChangeType.MERGE_CODES,
                'update_description': ChangeType.UPDATE_DESCRIPTION
            }.get(action, ChangeType.NO_CHANGE)

            return ProposedChange(
                change_type=change_type,
                error_code=result.get('error_code', 'unknown'),
                description=result.get('description', ''),
                reasoning=result.get('reasoning', ''),
                instance_info={
                    'sample_idx': instance.get('sample_idx', -1),
                    'question_preview': instance.get('question', '')[:100],
                    'ground_truth': instance.get('ground_truth', ''),
                    'prediction': instance.get('prediction', ''),
                    'failure_analysis': result.get('failure_analysis', '')
                },
                merge_targets=result.get('merge_targets', []),
                new_description=result.get('description', '')
            )

        except (json.JSONDecodeError, ValueError):
            return ProposedChange(
                change_type=ChangeType.NO_CHANGE,
                error_code='parsing_error',
                description='Error parsing analysis',
                reasoning=response_text,
                instance_info={'sample_idx': instance.get('sample_idx', -1)}
            )

    def present_change_to_human(self, change: ProposedChange) -> Tuple[bool, str]:
        """Present a proposed change to the human for approval."""

        print("\n" + "="*80)
        print("PROPOSED CHANGE")
        print("="*80)

        if change.change_type == ChangeType.NO_CHANGE:
            print(f"Action: Assign to existing code '{change.error_code}'")
            print(f"Instance: {change.instance_info.get('question_preview', 'N/A')}...")
            print(f"Analysis: {change.instance_info.get('failure_analysis', 'N/A')}")
            return True, ""  # Auto-approve assignments to existing codes

        elif change.change_type == ChangeType.NEW_CODE:
            print(f"Action: PROPOSE NEW CODE")
            print(f"New Code: '{change.error_code}'")
            print(f"Description: {change.description}")
            print(f"Instance: {change.instance_info.get('question_preview', 'N/A')}...")
            print(f"Reasoning: {change.reasoning}")

        elif change.change_type == ChangeType.MERGE_CODES:
            print(f"Action: PROPOSE MERGE")
            print(f"Merge: {change.merge_targets} -> '{change.error_code}'")
            print(f"New Description: {change.description}")
            print(f"Reasoning: {change.reasoning}")

        elif change.change_type == ChangeType.UPDATE_DESCRIPTION:
            print(f"Action: UPDATE DESCRIPTION")
            print(f"Code: '{change.error_code}'")
            print(f"New Description: {change.new_description}")
            print(f"Reasoning: {change.reasoning}")

        print("-"*80)
        print("Options: [y]es / [n]o / [m]odify / [s]kip / [q]uit")

        while True:
            response = input("Your decision: ").strip().lower()
            if response in ['y', 'yes']:
                return True, ""
            elif response in ['n', 'no']:
                return False, ""
            elif response in ['m', 'modify']:
                modification = input("Enter modification: ").strip()
                return True, modification
            elif response in ['s', 'skip']:
                return False, "skip"
            elif response in ['q', 'quit']:
                return False, "quit"
            else:
                print("Invalid option. Please enter y/n/m/s/q")

    def apply_change(self, change: ProposedChange, modification: str = ""):
        """Apply an approved change to the code set."""

        if change.change_type == ChangeType.NO_CHANGE:
            # Just assign to existing code
            if change.error_code in self.error_codes:
                self.error_codes[change.error_code].add_example(change.instance_info)
            self.consecutive_no_changes += 1

        elif change.change_type == ChangeType.NEW_CODE:
            label = modification if modification else change.error_code
            description = change.description

            new_code = ErrorCode(
                code_id=f"EC{len(self.error_codes)+1:03d}",
                label=label,
                description=description,
                examples=[change.instance_info],
                count=1
            )
            self.error_codes[label] = new_code
            self.consecutive_no_changes = 0
            print(f"Added new code: {label}")

        elif change.change_type == ChangeType.MERGE_CODES:
            # Create merged code
            merged_label = modification if modification else change.error_code
            merged_examples = []
            merged_count = 0

            for target in change.merge_targets:
                if target in self.error_codes:
                    merged_examples.extend(self.error_codes[target].examples)
                    merged_count += self.error_codes[target].count
                    del self.error_codes[target]

            new_code = ErrorCode(
                code_id=f"EC{len(self.error_codes)+1:03d}",
                label=merged_label,
                description=change.description,
                examples=merged_examples[:5],
                count=merged_count + 1,
                merged_from=change.merge_targets
            )
            self.error_codes[merged_label] = new_code
            self.consecutive_no_changes = 0
            print(f"Merged codes into: {merged_label}")

        elif change.change_type == ChangeType.UPDATE_DESCRIPTION:
            if change.error_code in self.error_codes:
                self.error_codes[change.error_code].description = (
                    modification if modification else change.new_description
                )
                self.error_codes[change.error_code].add_example(change.instance_info)
            self.consecutive_no_changes = 0

        # Record the change
        self.change_history.append({
            'change_type': change.change_type.value,
            'error_code': change.error_code,
            'approved': True,
            'modification': modification
        })

    def check_saturation(self) -> bool:
        """Check if saturation criterion is met."""
        if self.consecutive_no_changes >= self.saturation_threshold:
            print(f"\n*** SATURATION REACHED: {self.consecutive_no_changes} consecutive instances without new codes ***")
            return True
        return False

    def run_constant_comparison(self, new_file_path: str, interactive: bool = True) -> Dict[str, ErrorCode]:
        """Run constant comparison on a new file."""

        print(f"Loading new errors from {new_file_path}...")
        new_errors = self.load_new_errors(new_file_path)
        print(f"Found {len(new_errors)} incorrect predictions")

        for i, instance in enumerate(new_errors):
            print(f"\nProcessing instance {i+1}/{len(new_errors)} (consecutive_no_change: {self.consecutive_no_changes})")

            # Analyze the instance
            change = self.analyze_for_comparison(instance)

            if interactive and change.change_type != ChangeType.NO_CHANGE:
                # Present to human for approval
                approved, modification = self.present_change_to_human(change)

                if modification == "quit":
                    print("Stopping at user request.")
                    break
                elif modification == "skip":
                    continue
                elif approved:
                    self.apply_change(change, modification)
                else:
                    # Record rejection
                    self.change_history.append({
                        'change_type': change.change_type.value,
                        'error_code': change.error_code,
                        'approved': False
                    })
                    # Assign to most similar existing code or unknown
                    if change.error_code not in self.error_codes:
                        change.error_code = "uncategorized"
                        if "uncategorized" not in self.error_codes:
                            self.error_codes["uncategorized"] = ErrorCode(
                                code_id="EC000",
                                label="uncategorized",
                                description="Errors that don't fit existing categories"
                            )
                    self.error_codes[change.error_code].add_example(change.instance_info)
            else:
                # Non-interactive or no change needed
                self.apply_change(change)

            # Check saturation
            if self.check_saturation():
                user_continue = input("Continue anyway? (y/n): ").strip().lower()
                if user_continue != 'y':
                    break
                self.consecutive_no_changes = 0

        return self.error_codes

    def generate_summary(self) -> str:
        """Generate a summary of the current error codes."""
        sorted_codes = sorted(self.error_codes.values(), key=lambda x: x.count, reverse=True)
        total = sum(c.count for c in sorted_codes)

        lines = ["# Error Analysis Summary - Phase 2: Constant Comparison\n"]
        lines.append(f"Total errors analyzed: {total}")
        lines.append(f"Total error codes: {len(sorted_codes)}")
        lines.append(f"Saturation counter: {self.consecutive_no_changes}/{self.saturation_threshold}\n")
        lines.append("| Error Label | Description | Examples | Count | Percentage |")
        lines.append("|-------------|-------------|----------|-------|------------|")

        for code in sorted_codes:
            pct = (code.count / total * 100) if total > 0 else 0
            desc = code.description[:60] + "..." if len(code.description) > 60 else code.description
            # Format 1-2 examples
            examples_str = ""
            if code.examples:
                examples_str = "; ".join([
                    ex.get('question_preview', 'N/A')[:40] + "..."
                    for ex in code.examples[:2]
                ])
            lines.append(f"| {code.label} | {desc} | {examples_str[:80]} | {code.count} | {pct:.1f}% |")

        return "\n".join(lines)

    def save_results(self, output_dir: str, prefix: str = "phase2"):
        """Save results to files."""
        os.makedirs(output_dir, exist_ok=True)

        # Save summary
        with open(os.path.join(output_dir, f"{prefix}_summary.md"), 'w') as f:
            f.write(self.generate_summary())

        # Save codes as JSON
        codes_data = {
            "total_codes": len(self.error_codes),
            "saturation_counter": self.consecutive_no_changes,
            "codes": [code.to_dict() for code in self.error_codes.values()]
        }
        with open(os.path.join(output_dir, f"{prefix}_codes.json"), 'w') as f:
            json.dump(codes_data, f, indent=2)

        # Save change history
        with open(os.path.join(output_dir, f"{prefix}_change_history.jsonl"), 'w') as f:
            for change in self.change_history:
                f.write(json.dumps(change) + "\n")

        print(f"Results saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Phase 2: Constant Comparison for Error Analysis")
    parser.add_argument("phase1_codes", help="Path to Phase 1 codes JSON file")
    parser.add_argument("new_file", help="New .jsonl file to analyze")
    parser.add_argument("--output-dir", "-o", default="./output/error_analysis",
                        help="Output directory for results")
    parser.add_argument("--non-interactive", action="store_true",
                        help="Run without human approval (auto-approve all changes)")
    parser.add_argument("--saturation-threshold", "-s", type=int, default=30,
                        help="Number of consecutive no-change instances for saturation")
    parser.add_argument("--model", "-m", default=None,
                        help="Model to use (default: claude-sonnet-4-20250514 for anthropic, gpt-5.2 for openai)")
    parser.add_argument("--backend", "-b", default="openai", choices=["anthropic", "openai"],
                        help="LLM backend to use: 'anthropic' for Claude, 'openai' for GPT/Codex (default: openai)")
    parser.add_argument("--prefix", "-p", default="phase2",
                        help="Prefix for output files")

    args = parser.parse_args()

    # Set default model based on backend
    if args.model is None:
        args.model = "claude-sonnet-4-20250514" if args.backend == "anthropic" else "gpt-5.2"

    # Validate input files
    if not os.path.exists(args.phase1_codes):
        print(f"Error: Phase 1 codes file not found: {args.phase1_codes}")
        return 1
    if not os.path.exists(args.new_file):
        print(f"Error: New file not found: {args.new_file}")
        return 1

    # Run constant comparison
    agent = ConstantComparisonAgent(model=args.model, backend=args.backend)
    agent.saturation_threshold = args.saturation_threshold
    agent.load_phase1_results(args.phase1_codes)

    agent.run_constant_comparison(
        args.new_file,
        interactive=not args.non_interactive
    )

    agent.save_results(args.output_dir, args.prefix)

    # Print summary
    print("\n" + "="*80)
    print(agent.generate_summary())

    return 0


if __name__ == "__main__":
    exit(main())
