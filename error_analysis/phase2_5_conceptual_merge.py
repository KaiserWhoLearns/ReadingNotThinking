#!/usr/bin/env python3
"""
Phase 2.5: Conceptual Merge

This module performs conceptual consolidation of error codes from Phase 2 output.
Unlike Phase 2, this phase does NOT look at individual error instances—it only
analyzes the codebook itself (labels, descriptions, counts) to identify merge
opportunities based on conceptual similarity.

Input:
- Phase 2 codes JSON file

Process:
- LLM reviews the entire codebook conceptually
- Proposes merges based on semantic similarity of labels/descriptions
- Human approves or rejects each proposed merge
- Continues until no more merges are proposed

Output:
- Consolidated codebook with ~30-40 generalizable codes
"""

import json
import os
import argparse
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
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


@dataclass
class ErrorCode:
    """Represents an error code/label."""
    code_id: str
    label: str
    description: str
    examples: List[Dict[str, Any]] = field(default_factory=list)
    count: int = 0
    merged_from: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class MergeProposal:
    """Represents a proposed merge of multiple codes."""
    merge_targets: List[str]
    new_label: str
    new_description: str
    reasoning: str


class ConceptualMergeAgent:
    """Agent for performing conceptual merging of error codes."""

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-sonnet-4-20250514",
                 backend: str = "anthropic"):
        self.backend = backend
        self.model = model
        self.error_codes: Dict[str, ErrorCode] = {}
        self.merge_history: List[Dict] = []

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
                max_tokens=2048,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text
        elif self.backend == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                max_completion_tokens=2048,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content

    def load_phase2_results(self, phase2_codes_path: str):
        """Load existing error codes from Phase 2 output."""
        with open(phase2_codes_path, 'r') as f:
            data = json.load(f)

        for code_data in data.get('codes', []):
            code = ErrorCode(
                code_id=code_data['code_id'],
                label=code_data['label'],
                description=code_data['description'],
                examples=code_data.get('examples', []),
                count=code_data.get('count', 0),
                merged_from=code_data.get('merged_from', [])
            )
            self.error_codes[code.label] = code

        print(f"Loaded {len(self.error_codes)} error codes from Phase 2")

    def format_codebook_for_analysis(self) -> str:
        """Format the entire codebook for LLM analysis.

        Only shows label and description - no counts, percentages, or merge history.
        This ensures the model merges based on conceptual similarity, not statistics.
        """
        lines = []
        # Sort alphabetically by label for consistent presentation
        sorted_codes = sorted(self.error_codes.values(), key=lambda x: x.label.lower())

        for code in sorted_codes:
            lines.append(f"- {code.label}")
            lines.append(f"  Description: {code.description}")
            lines.append("")

        return "\n".join(lines)

    def propose_merges(self) -> List[MergeProposal]:
        """Ask LLM to propose merges based on conceptual analysis of the codebook."""

        codebook_str = self.format_codebook_for_analysis()

        prompt = f"""You are performing AGGRESSIVE consolidation of an error codebook. You MUST propose merges.

CURRENT CODEBOOK ({len(self.error_codes)} codes):
{codebook_str}

GOAL: Reduce to 20-30 codes. You have {len(self.error_codes)} codes now. You MUST merge aggressively.

CRITICAL INSTRUCTIONS:
1. You MUST propose at least 3-5 merge operations in this response
2. Each merge should combine AS MANY related codes as possible (5, 10, 20+ codes per merge is encouraged)
3. Look for ALL codes that relate to the same broad category and merge them together
4. Do NOT just analyze - you MUST output concrete merge proposals

MERGE STRATEGY - Group codes into these broad categories:
- "Conceptual/Factual Error" - ANY code about wrong facts, domain knowledge, misunderstanding concepts
- "Reasoning Error" - ANY code about logic, inference, causal reasoning, analysis mistakes
- "Calculation/Mathematical Error" - ANY code about math, arithmetic, computation
- "Format/Output Error" - ANY code about formatting, extraction, following instructions
- "Question Interpretation Error" - ANY code about misreading or misunderstanding the question
- "Incomplete/Partial Response" - ANY code about stopping early, missing steps

EXAMPLE OF AGGRESSIVE MERGING:
If you see codes like: "Misapplies physics formula", "Wrong historical fact", "Confuses biology concept", "Incorrect chemistry knowledge", "Misunderstands economics principle"
→ Merge ALL of them into ONE code: "Conceptual/Factual Error"

DO NOT:
- Return empty proposals
- Return only 1-2 small merges
- Keep fine-grained topic-specific codes separate
- Just provide analysis without concrete merges

YOU MUST respond with merge proposals. Output JSON:
{{
    "proposals": [
        {{
            "merge_targets": ["Code1", "Code2", "Code3", "Code4", "Code5", ...],
            "new_label": "Broad Category Name",
            "new_description": "Description covering all merged codes",
            "reasoning": "Why merged"
        }}
    ]
}}"""

        response_text = self._call_llm(prompt)

        try:
            start = response_text.find('{')
            end = response_text.rfind('}') + 1
            result = json.loads(response_text[start:end])

            proposals = []
            for p in result.get('proposals', []):
                # Only include proposals where all targets exist
                valid_targets = [t for t in p.get('merge_targets', []) if t in self.error_codes]
                if len(valid_targets) >= 2:
                    proposals.append(MergeProposal(
                        merge_targets=valid_targets,
                        new_label=p.get('new_label', 'Unknown'),
                        new_description=p.get('new_description', ''),
                        reasoning=p.get('reasoning', '')
                    ))

            if result.get('analysis'):
                print(f"\nLLM Analysis: {result['analysis']}\n")

            return proposals

        except (json.JSONDecodeError, ValueError) as e:
            print(f"Error parsing LLM response: {e}")
            return []

    def present_merge_to_human(self, proposal: MergeProposal) -> Tuple[bool, str]:
        """Present a merge proposal to human for approval."""

        print("\n" + "=" * 80)
        print("PROPOSED MERGE")
        print("=" * 80)

        print(f"\nMerge these codes:")
        for target in proposal.merge_targets:
            if target in self.error_codes:
                code = self.error_codes[target]
                print(f"  - {target} (count: {code.count})")
                print(f"    Description: {code.description}")

        print(f"\nInto new code:")
        print(f"  Label: {proposal.new_label}")
        print(f"  Description: {proposal.new_description}")

        print(f"\nReasoning: {proposal.reasoning}")

        print("-" * 80)
        print("Options: [y]es / [n]o / [m]odify label / [d]escription / [q]uit")

        while True:
            response = input("Your decision: ").strip().lower()
            if response in ['y', 'yes']:
                return True, ""
            elif response in ['n', 'no']:
                return False, ""
            elif response in ['m', 'modify']:
                new_label = input("Enter new label: ").strip()
                return True, f"label:{new_label}"
            elif response in ['d', 'description']:
                new_desc = input("Enter new description: ").strip()
                return True, f"desc:{new_desc}"
            elif response in ['q', 'quit']:
                return False, "quit"
            else:
                print("Invalid option. Please enter y/n/m/d/q")

    def apply_merge(self, proposal: MergeProposal, modification: str = ""):
        """Apply an approved merge."""

        new_label = proposal.new_label
        new_description = proposal.new_description

        # Apply modifications
        if modification.startswith("label:"):
            new_label = modification[6:]
        elif modification.startswith("desc:"):
            new_description = modification[5:]

        # Collect examples and counts from merged codes
        merged_examples = []
        merged_count = 0
        all_merged_from = []

        for target in proposal.merge_targets:
            if target in self.error_codes:
                code = self.error_codes[target]
                merged_examples.extend(code.examples)
                merged_count += code.count
                all_merged_from.append(target)
                # Also include any codes that were previously merged into this one
                all_merged_from.extend(code.merged_from)
                del self.error_codes[target]

        # Create merged code
        new_code = ErrorCode(
            code_id=f"EC{len(self.error_codes) + 1:03d}",
            label=new_label,
            description=new_description,
            examples=merged_examples[:5],  # Keep up to 5 examples
            count=merged_count,
            merged_from=all_merged_from
        )
        self.error_codes[new_label] = new_code

        # Record the merge
        self.merge_history.append({
            'merge_targets': proposal.merge_targets,
            'new_label': new_label,
            'new_description': new_description,
            'reasoning': proposal.reasoning,
            'approved': True,
            'modification': modification
        })

        print(f"\nMerged {len(proposal.merge_targets)} codes into: {new_label}")
        print(f"Current codebook size: {len(self.error_codes)} codes")

    def run_conceptual_merge(self, target_codes: int = 25, min_codes: int = 20, max_codes: int = 30) -> Dict[str, ErrorCode]:
        """Run iterative conceptual merging until codebook reaches target size.

        Args:
            target_codes: Target number of codes to aim for (default: 25)
            min_codes: Stop merging if we reach this minimum (default: 20)
            max_codes: Keep merging until we're at or below this (default: 30)
        """

        round_num = 0

        while len(self.error_codes) > max_codes:
            round_num += 1
            print(f"\n{'=' * 80}")
            print(f"ROUND {round_num} - Current codebook: {len(self.error_codes)} codes (target: {min_codes}-{max_codes})")
            print("=" * 80)

            # Get merge proposals
            proposals = self.propose_merges()

            if not proposals:
                print(f"\nNo merges proposed. Retrying...")
                continue

            print(f"\nLLM proposed {len(proposals)} merge(s)")

            for i, proposal in enumerate(proposals):
                # Check if we've reached target
                if len(self.error_codes) <= min_codes:
                    print(f"\nReached minimum target ({min_codes} codes). Stopping.")
                    return self.error_codes

                print(f"\nProposal {i + 1}/{len(proposals)} (current: {len(self.error_codes)} codes)")

                approved, modification = self.present_merge_to_human(proposal)

                if modification == "quit":
                    print("Stopping at user request.")
                    return self.error_codes

                if approved:
                    self.apply_merge(proposal, modification)
                else:
                    self.merge_history.append({
                        'merge_targets': proposal.merge_targets,
                        'new_label': proposal.new_label,
                        'approved': False
                    })

        print(f"\nTarget reached! Final codebook: {len(self.error_codes)} codes")

        return self.error_codes

    def generate_summary(self) -> str:
        """Generate a summary of the consolidated codebook."""
        sorted_codes = sorted(self.error_codes.values(), key=lambda x: x.count, reverse=True)
        total = sum(c.count for c in sorted_codes)

        lines = ["# Error Analysis Summary - Phase 2.5: Conceptual Merge\n"]
        lines.append(f"Total errors covered: {total}")
        lines.append(f"Final number of codes: {len(sorted_codes)}")
        lines.append(f"Merges performed: {sum(1 for m in self.merge_history if m.get('approved', False))}\n")

        lines.append("| Error Label | Description | Count | Percentage | Merged From |")
        lines.append("|-------------|-------------|-------|------------|-------------|")

        for code in sorted_codes:
            pct = (code.count / total * 100) if total > 0 else 0
            desc = code.description[:50] + "..." if len(code.description) > 50 else code.description
            merged_from = ", ".join(code.merged_from[:3])
            if len(code.merged_from) > 3:
                merged_from += f" (+{len(code.merged_from) - 3} more)"
            lines.append(f"| {code.label} | {desc} | {code.count} | {pct:.1f}% | {merged_from} |")

        return "\n".join(lines)

    def save_results(self, output_dir: str, prefix: str = "phase2_5"):
        """Save results to files."""
        os.makedirs(output_dir, exist_ok=True)

        # Save summary
        with open(os.path.join(output_dir, f"{prefix}_summary.md"), 'w') as f:
            f.write(self.generate_summary())

        # Save codes as JSON
        codes_data = {
            "total_codes": len(self.error_codes),
            "codes": [code.to_dict() for code in self.error_codes.values()]
        }
        with open(os.path.join(output_dir, f"{prefix}_codes.json"), 'w') as f:
            json.dump(codes_data, f, indent=2)

        # Save merge history
        with open(os.path.join(output_dir, f"{prefix}_merge_history.jsonl"), 'w') as f:
            for merge in self.merge_history:
                f.write(json.dumps(merge) + "\n")

        print(f"Results saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Phase 2.5: Conceptual Merge for Error Analysis")
    parser.add_argument("phase2_codes", help="Path to Phase 2 codes JSON file")
    parser.add_argument("--output-dir", "-o", default="./output/error_analysis",
                        help="Output directory for results")
    parser.add_argument("--target-codes", "-t", type=int, default=25,
                        help="Target number of codes to aim for (default: 25)")
    parser.add_argument("--min-codes", type=int, default=20,
                        help="Stop merging at this minimum (default: 20)")
    parser.add_argument("--max-codes", type=int, default=30,
                        help="Keep merging until at or below this (default: 30)")
    parser.add_argument("--model", "-m", default=None,
                        help="Model to use (default: claude-sonnet-4-20250514 for anthropic, gpt-4o for openai)")
    parser.add_argument("--backend", "-b", default="openai", choices=["anthropic", "openai"],
                        help="LLM backend to use (default: openai)")
    parser.add_argument("--prefix", "-p", default="phase2_5",
                        help="Prefix for output files")

    args = parser.parse_args()

    # Set default model based on backend
    if args.model is None:
        args.model = "claude-sonnet-4-20250514" if args.backend == "anthropic" else "gpt-4o"

    # Validate input file
    if not os.path.exists(args.phase2_codes):
        print(f"Error: Phase 2 codes file not found: {args.phase2_codes}")
        return 1

    # Run conceptual merge
    agent = ConceptualMergeAgent(model=args.model, backend=args.backend)
    agent.load_phase2_results(args.phase2_codes)

    print(f"\nStarting conceptual merge (target: {args.min_codes}-{args.max_codes} codes)")
    print(f"Initial codebook: {len(agent.error_codes)} codes")

    agent.run_conceptual_merge(
        target_codes=args.target_codes,
        min_codes=args.min_codes,
        max_codes=args.max_codes
    )
    agent.save_results(args.output_dir, args.prefix)

    # Print summary
    print("\n" + "=" * 80)
    print(agent.generate_summary())

    return 0


if __name__ == "__main__":
    exit(main())
