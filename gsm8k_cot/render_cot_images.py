#!/usr/bin/env python3
"""Render GSM8K Pure Image inputs with "Please think step-by-step." at the end of the image text.

Uses the renderer from data_utils/prepare_gsm8k_jsonl.py, so the added sentence is the only
change to the text. Because the renderer picks the largest font that fits, the longer text
gets a smaller font on 653 of the 1,319 test images (by 4pt on 603 and by 8pt on 50).
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data_utils'))
from prepare_gsm8k_jsonl import create_question_image

INSTRUCTION = '\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.'
COT_SENTENCE = '\nPlease think step-by-step.'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source_jsonl', required=True, help='gsm8k_test.jsonl from data_utils/prepare_gsm8k_jsonl.py')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--font_path', required=True, help='DejaVuSans.ttf, the font used for the paper')
    args = parser.parse_args()

    images_dir = os.path.join(args.output_dir, 'gsm8k_test_images')
    os.makedirs(images_dir, exist_ok=True)
    shutil.copyfile(args.source_jsonl, os.path.join(args.output_dir, 'gsm8k_test.jsonl'))
    with open(args.source_jsonl, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for row in rows:
        # no_instruction=True stops the renderer appending INSTRUCTION a second time.
        create_question_image(row['question'] + INSTRUCTION + COT_SENTENCE, args.font_path,
                              os.path.join(images_dir, row['image_path']), no_instruction=True)
    print(f'Rendered {len(rows)} images to {images_dir}')


if __name__ == '__main__':
    main()
