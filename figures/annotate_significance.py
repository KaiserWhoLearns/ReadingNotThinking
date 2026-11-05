#!/usr/bin/env python3
"""Annotate existing manuscript tables from verified, Holm-adjusted paired tests.

Detailed estimates remain in output/analysis; no CI tables are needed in
 the manuscript. Rerunnable without duplicating annotations.
"""
import csv
import re
from pathlib import Path

from paths import ANALYSIS_DIR, DATA_DIR, FIGURES_DIR, TABLES_DIR  # noqa: E402
ROOT = DATA_DIR
OUT = ANALYSIS_DIR
SIG = r'$^{\dagger}$'
CLOSURE = r'$^{\ddagger}$'
MODES = ['mixed', 'image', 'ocr_1p', 'ocr_2p']
DATASETS = {'MMLU', 'GPQA', 'GSM8K', 'ARC', 'HumanEval'}


def rows(name):
    return list(csv.DictReader((OUT / name).open()))


def strip_marks(text):
    for mark in (SIG, CLOSURE):
        text = text.replace(mark, '')
    return text


def append(cell, mark):
    # Insert before the row terminator when this is the final column.
    match = re.search(r'\s*\\\\\s*$', cell)
    if match:
        return cell[:match.start()].rstrip() + mark + cell[match.start():]
    return cell.rstrip() + mark + (' ' if cell.endswith(' ') else '')


def diagnostic_lookup():
    return {(r['dataset'], r['model'], r['mode']): r for r in rows('sig_table1_contrasts.csv')}


def diagnostic_mark(lookup, dataset, model, mode):
    row = lookup.get((dataset, model, mode))
    if row is None:
        assert dataset == 'HumanEval' and model == 'Qwen2.5-32B-VL'
        return ''
    return SIG if row['significant_holm_05'] == 'yes' else ''


def annotate_diagnostic(path, lookup, full=False, human=False):
    content = strip_marks(path.read_text())
    output, current, count = [], None, 0
    for line in content.splitlines():
        if full:
            group = re.search(r'\\textbf\{(MMLU|GPQA|ARC|GSM8K|HumanEval) ', line)
            if group:
                current = group[1]
            elif r'\multicolumn{8}{@{}l}{\textbf{' in line:
                current = None
        cols = line.split('&')
        if full and current and len(cols) == 8 and not line.lstrip().startswith('\\'):
            model = cols[0].strip()
            for idx, mode in ((4, 'ocr_1p'), (5, 'ocr_2p'), (6, 'image'), (7, 'mixed')):
                cols[idx] = append(cols[idx], diagnostic_mark(lookup, current, model, mode)); count += 1
            line = '&'.join(cols)
        elif not full and r'\tiny{' in line and not line.lstrip().startswith('%'):
            if human:
                blocks = [(0, 'HumanEval')]
                assert len(cols) == 6
            else:
                assert len(cols) == 14
                if r'\textbf{MMLU}' in cols[0]: current = ('MMLU', 'GPQA')
                if r'\textbf{ARC}' in cols[0]: current = ('ARC', 'GSM8K')
                blocks = [(1, current[0]), (8, current[1])]
            for start, ds in blocks:
                model = re.search(r'\\tiny\{([^}]+)\}', cols[start])[1]
                for offset, mode in enumerate(MODES, start=2):
                    mark = diagnostic_mark(lookup, ds, model, mode)
                    cols[start + offset] = append(cols[start + offset], mark)
                    count += 1
            line = '&'.join(cols)
        output.append(line)
    assert count == (140 if full else 28 if human else 112), (path, count)
    text = '\n'.join(output) + '\n'
    # Caption insertion is idempotent and applies only to the tested diagnostic blocks.
    note = (r' For the five diagnostic benchmarks, $^{\dagger}$ marks a significant difference from Pure Text (Holm-adjusted $p<0.05$; Appendix~\ref{app:significance}).'
            if full else r' $^{\dagger}$: significant difference from Pure Text (Holm-adjusted $p<0.05$; Appendix~\ref{app:significance}).')
    # strip_marks removed symbols in a previously inserted caption, so replace the full annotation clause.
    text = re.sub(r' For the five diagnostic benchmarks, .*?Appendix~\\ref\{app:significance\}\)\.', '', text)
    text = re.sub(r' (?:\$\^\{\\dagger\}\$)?: significant difference from Pure Text \(Holm-adjusted \$p<0\.05\$; Appendix~\\ref\{app:significance\}\)\.', '', text)
    if full:
        needle = r'}\label{app:tab:fulltable}'
    elif human:
        needle = '\n\\label{tab:humaneval_results}'
    else:
        needle = '\n\\label{tab:overall_across_tasks}'
    if full:
        text = text.replace(needle, note + needle)
    else:
        at = text.index(needle)
        assert text[at-1] == '}'
        text = text[:at-1] + note + text[at-1:]
    path.write_text(text)


def annotate_distilled():
    lookup = {(r['model'], r['train_set'], r['eval_set'], r['contrast']): r for r in rows('sig_table3_contrasts.csv')}
    def mark(model, train, ds, contrast, symbol=SIG):
        r = lookup.get((model, train, ds, contrast))
        if r is None:
            assert (model, train, ds) == ('InternVL3-8B', 'MMLU', 'GSM8K')
            return ''
        return symbol if r['significant_holm_05'] == 'yes' else ''
    path = TABLES_DIR / 'self_distill_result.tex'
    text = strip_marks(path.read_text())
    output, train, count = [], None, 0
    for line in text.splitlines():
        cols = line.split('&')
        if len(cols) == 14 and not line.lstrip().startswith('%') and cols[1].strip() in {'GSM8K', 'ARC', 'MMLU', r'MMMU-Pro$^{\star}$'}:
            found = re.search(r'\\multirow\{4\}\{\*\}\{(GSM8K|MMLU)\}', cols[0])
            if found: train = found[1]
            for start, model in [(0, 'Qwen3-VL-8B'), (7, 'InternVL3-8B')]:
                ds = cols[start+1].strip().split('$')[0]
                if ds == 'MMMU-Pro':
                    for idx, contrast in [(4, 'text change: dist T - base T'), (5, 'image gain: dist I - base I')]:
                        cols[start+idx] = append(cols[start+idx], mark(model, train, ds, contrast))
                else:
                    cell = cols[start+6]
                    left, right = cell.split(r'${\to}$')
                    left = append(left, mark(model, train, ds, 'baseline gap: base T - base I'))
                    right = append(right, mark(model, train, ds, 'residual gap: dist T - dist I'))
                    closure = mark(model, train, ds, 'gap closure: (base T-I) - (dist T-I)', CLOSURE)
                    right = append(right, closure)
                    cols[start+6] = left + r'${\to}$' + right
                count += 1
            line = '&'.join(cols)
        output.append(line)
    assert count == 16
    text = '\n'.join(output) + '\n'
    old = r' $^{\dagger}$ marks significant baseline/residual gaps or MMMU-Pro changes from baseline; $^{\ddagger}$ marks significant signed gap closure (Holm-adjusted $p<0.05$; Appendix~\ref{app:significance}).'
    text = text.replace(strip_marks(old), '').replace(old, '')
    needle = '\n\\label{tab:self_distill}'
    at = text.index(needle); assert text[at-1] == '}'
    text = text[:at-1] + old + text[at-1:]
    path.write_text(text)


def main():
    lookup = diagnostic_lookup()
    annotate_diagnostic(TABLES_DIR / 'overall_perf.tex', lookup)
    annotate_diagnostic(TABLES_DIR / 'humaneval_table.tex', lookup, human=True)
    annotate_diagnostic(TABLES_DIR / 'full_six_dataset_table.tex', lookup, full=True)
    annotate_distilled()
    print('Annotated 140 diagnostic contrasts in existing tables and 16 self-distillation configurations.')


if __name__ == '__main__':
    main()
