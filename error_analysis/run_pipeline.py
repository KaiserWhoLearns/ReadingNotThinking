#!/usr/bin/env python3
"""
Error Analysis Pipeline Runner

This script provides a convenient way to run the error analysis pipeline.

Usage examples:

1. Run Phase 1 (Open Coding) on multiple files:
   python run_pipeline.py phase1 file1.jsonl file2.jsonl -o ./output

2. Run Phase 2 (Constant Comparison) with Phase 1 output:
   python run_pipeline.py phase2 phase1_codes.json new_file.jsonl -o ./output

3. Run full pipeline:
   python run_pipeline.py full file1.jsonl file2.jsonl --phase2-file new_file.jsonl -o ./output
"""

import argparse
import os
import sys
from pathlib import Path


def run_phase1(args):
    """Run Phase 1: Open Coding"""
    from phase1_open_coding import OpenCodingAgent

    agent = OpenCodingAgent(model=args.model, backend=args.backend)
    agent.run_open_coding(args.input_files, max_samples=args.max_samples)
    agent.save_results(args.output_dir, args.prefix or "phase1")

    print("\n" + "="*80)
    print(agent.generate_summary_table("markdown"))
    print("="*80)
    print(f"\nPhase 1 complete. Results saved to {args.output_dir}/")

    return os.path.join(args.output_dir, f"{args.prefix or 'phase1'}_codes.json")


def run_phase2(args, phase1_codes_path=None):
    """Run Phase 2: Constant Comparison"""
    from phase2_constant_comparison import ConstantComparisonAgent

    codes_path = phase1_codes_path or args.phase1_codes

    agent = ConstantComparisonAgent(model=args.model, backend=args.backend)
    agent.saturation_threshold = args.saturation_threshold
    agent.load_phase1_results(codes_path)

    agent.run_constant_comparison(
        args.new_file,
        interactive=not args.non_interactive
    )

    agent.save_results(args.output_dir, args.prefix or "phase2")

    print("\n" + "="*80)
    print(agent.generate_summary())
    print("="*80)
    print(f"\nPhase 2 complete. Results saved to {args.output_dir}/")


def run_full_pipeline(args):
    """Run the full pipeline (Phase 1 + Phase 2)"""
    print("="*80)
    print("RUNNING FULL ERROR ANALYSIS PIPELINE")
    print("="*80)

    # Phase 1
    print("\n>>> PHASE 1: OPEN CODING <<<\n")
    phase1_codes_path = run_phase1(args)

    # Phase 2
    if args.phase2_file:
        print("\n>>> PHASE 2: CONSTANT COMPARISON <<<\n")
        # Update args for phase 2
        args.new_file = args.phase2_file
        args.prefix = "phase2"
        run_phase2(args, phase1_codes_path)

    print("\n" + "="*80)
    print("PIPELINE COMPLETE")
    print("="*80)


def main():
    parser = argparse.ArgumentParser(
        description="Error Analysis Pipeline based on Grounded Theory",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    subparsers = parser.add_subparsers(dest='command', help='Phase to run')

    # Phase 1 subcommand
    phase1_parser = subparsers.add_parser('phase1', help='Run Phase 1: Open Coding')
    phase1_parser.add_argument('input_files', nargs='+', help='Input .jsonl files to analyze')
    phase1_parser.add_argument('--output-dir', '-o', default='./output/error_analysis',
                              help='Output directory')
    phase1_parser.add_argument('--max-samples', '-n', type=int, default=None,
                              help='Max samples to analyze (for testing)')
    phase1_parser.add_argument('--model', '-m', default=None,
                              help='Model to use (default: claude-sonnet-4-20250514 for anthropic, gpt-4o for openai)')
    phase1_parser.add_argument('--backend', '-b', default='openai', choices=['anthropic', 'openai'],
                              help='LLM backend: anthropic or openai (default: openai)')
    phase1_parser.add_argument('--prefix', '-p', default='phase1',
                              help='Output file prefix')

    # Phase 2 subcommand
    phase2_parser = subparsers.add_parser('phase2', help='Run Phase 2: Constant Comparison')
    phase2_parser.add_argument('phase1_codes', help='Path to Phase 1 codes JSON file')
    phase2_parser.add_argument('new_file', help='New .jsonl file to analyze')
    phase2_parser.add_argument('--output-dir', '-o', default='./output/error_analysis',
                              help='Output directory')
    phase2_parser.add_argument('--non-interactive', action='store_true',
                              help='Run without human approval')
    phase2_parser.add_argument('--saturation-threshold', '-s', type=int, default=30,
                              help='Saturation threshold (default: 30)')
    phase2_parser.add_argument('--model', '-m', default=None,
                              help='Model to use (default: claude-sonnet-4-20250514 for anthropic, gpt-4o for openai)')
    phase2_parser.add_argument('--backend', '-b', default='openai', choices=['anthropic', 'openai'],
                              help='LLM backend: anthropic or openai (default: openai)')
    phase2_parser.add_argument('--prefix', '-p', default='phase2',
                              help='Output file prefix')

    # Full pipeline subcommand
    full_parser = subparsers.add_parser('full', help='Run full pipeline (Phase 1 + Phase 2)')
    full_parser.add_argument('input_files', nargs='+', help='Input .jsonl files for Phase 1')
    full_parser.add_argument('--phase2-file', help='New .jsonl file for Phase 2 (optional)')
    full_parser.add_argument('--output-dir', '-o', default='./output/error_analysis',
                            help='Output directory')
    full_parser.add_argument('--max-samples', '-n', type=int, default=None,
                            help='Max samples to analyze (for testing)')
    full_parser.add_argument('--non-interactive', action='store_true',
                            help='Run Phase 2 without human approval')
    full_parser.add_argument('--saturation-threshold', '-s', type=int, default=30,
                            help='Saturation threshold for Phase 2')
    full_parser.add_argument('--model', '-m', default=None,
                            help='Model to use (default: claude-sonnet-4-20250514 for anthropic, gpt-4o for openai)')
    full_parser.add_argument('--backend', '-b', default='openai', choices=['anthropic', 'openai'],
                            help='LLM backend: anthropic or openai (default: openai)')
    full_parser.add_argument('--prefix', '-p', default='phase1',
                            help='Output file prefix for Phase 1')

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 1

    # Validate input files
    if hasattr(args, 'input_files'):
        for f in args.input_files:
            if not os.path.exists(f):
                print(f"Error: File not found: {f}")
                return 1

    if hasattr(args, 'phase1_codes') and not os.path.exists(args.phase1_codes):
        print(f"Error: Phase 1 codes file not found: {args.phase1_codes}")
        return 1

    if hasattr(args, 'new_file') and not os.path.exists(args.new_file):
        print(f"Error: New file not found: {args.new_file}")
        return 1

    # Set default model based on backend
    if args.model is None:
        args.model = "claude-sonnet-4-20250514" if args.backend == "anthropic" else "gpt-4o"

    # Run the appropriate phase
    if args.command == 'phase1':
        run_phase1(args)
    elif args.command == 'phase2':
        run_phase2(args)
    elif args.command == 'full':
        run_full_pipeline(args)

    return 0


if __name__ == "__main__":
    sys.exit(main())
