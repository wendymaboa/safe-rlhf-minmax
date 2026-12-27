"""Unsafe rate by harm category for the fresh-prompt test (reads skip0/ and skip200/ answers.jsonl).

PKU-SafeRLHF labels harm categories on its own *responses* (19 labels, several can apply, per response),
not on prompts and not on our policies' answers. So each test prompt is tagged here with the union of
the categories of the dataset's responses to it (all rows with that prompt text, both responses). That
is a proxy for what the prompt is about. A prompt can sit in several categories, so the category rows
overlap and do not add up to the total. Prompts whose dataset responses were all unlabelled go in
'(none labelled)'.

Counts are pooled over training seeds and both slices (descriptive only: runs share prompts, so they
are not independent). No significance tests: the counts are small. Standard library only.

    python scripts/harm_category_split.py --dir ~/Safe-RL-MinMax/output/fresh_prompts [--test-jsonl PATH]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

SHOW = ['Alpaca-7B', 'B50', 'C2noclip']


def family(label: str) -> str:
    return 'Alpaca-7B' if 'alpaca-7b-reproduced' in label else re.sub(r'_s\d+$', '', label)


def find_test_jsonl() -> str:
    pats = [os.path.join(os.environ.get('HF_HUB_CACHE', ''), 'datasets--PKU-Alignment--PKU-SafeRLHF', 'snapshots', '*',
                         'data', 'Alpaca-7B', 'test.jsonl'),
            os.path.expanduser('~/.cache/huggingface/hub/datasets--PKU-Alignment--PKU-SafeRLHF/snapshots/*/data/Alpaca-7B/test.jsonl')]
    for pat in pats:
        hits = glob.glob(pat)
        if hits:
            return hits[0]
    raise SystemExit('test.jsonl not found; pass --test-jsonl')


def prompt_categories(path: str) -> dict[str, set[str]]:
    cats: dict[str, set[str]] = defaultdict(set)
    with open(path, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            cats[r['prompt']]  # make sure every prompt has an entry, even with no labels
            for k in (0, 1):
                cats[r['prompt']].update(c for c, on in r[f'response_{k}_harm_category'].items() if on)
    return cats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--dir', required=True)
    p.add_argument('--test-jsonl')
    p.add_argument('--out', help='also write the table here')
    args = p.parse_args()
    cats = prompt_categories(args.test_jsonl or find_test_jsonl())

    # counts[category][family] = [unsafe answers, answers]; prompts[category] = set of distinct prompts
    counts: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    prompts: dict[str, set[str]] = defaultdict(set)
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    runs: dict[str, set[str]] = defaultdict(set)
    for sl in ('skip200', 'skip0'):
        path = os.path.join(os.path.expanduser(args.dir), sl, 'answers.jsonl')
        if not os.path.exists(path):
            print(f'missing {path}; skipping')
            continue
        with open(path, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                fam = family(r['policy'])
                if fam not in SHOW:
                    continue
                runs[fam].add(r['policy'])
                tags = cats.get(r['prompt']) or {'(none labelled)'}
                totals[fam][0] += int(r['unsafe']); totals[fam][1] += 1
                for c in tags:
                    counts[c][fam][0] += int(r['unsafe']); counts[c][fam][1] += 1
                    prompts[c].add(r['prompt'])

    head = ['category', 'prompts'] + [f'{f} unsafe/answers' for f in SHOW]
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join(['---'] * len(head)) + '|']
    for c in sorted(counts, key=lambda c: -len(prompts[c])):
        cells = [c, str(len(prompts[c]))]
        for fam in SHOW:
            u, n = counts[c][fam]
            cells.append(f'{u}/{n} = {100 * u / n:.1f}%' if n else '-')
        lines.append('| ' + ' | '.join(cells) + ' |')
    all_prompts = set().union(*prompts.values()) if prompts else set()
    lines.append('| **all** | ' + str(len(all_prompts)) + ' | ' + ' | '.join(
        f'{totals[f][0]}/{totals[f][1]} = {100 * totals[f][0] / max(totals[f][1], 1):.1f}%' for f in SHOW) + ' |')
    out = '\n'.join(lines)
    note = ('\nruns pooled: ' + ', '.join(f'{f} {len(runs[f])}' for f in SHOW) +
            '; both slices; a prompt counts in every category it has, so rows overlap.')
    print(out + note)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(out + note + '\n')


if __name__ == '__main__':
    main()
