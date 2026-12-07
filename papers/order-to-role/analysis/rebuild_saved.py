#!/usr/bin/env python
"""Rebuild Order-to-Role tables and figures from archived outputs, without models.

Run from any directory. The destination must be outside the checkout, so the
archived results, frozen summaries and committed figures remain untouched.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[3]
ANALYSIS = Path('papers/order-to-role/analysis')
RESULTS_COMMIT = '25c6914e29473e4b1a1063600c48743f68b705c3'
CODE_COMMIT = '9c437928f61351a72e8d7be4cac6d3a964844a7e'


def commands(out: Path, wiki_file: Path | None = None):
    """List the saved-output analyses in dependency order; never call a model runner."""
    tables, figures = out / 'tables', out / 'figures'
    jobs = []

    def add(script, *args):
        jobs.append([sys.executable, str(script), *map(str, args)])

    add(ANALYSIS / 'build_results.py', '--results', 'results', '--code', '.', '--out', out,
        '--results-commit', RESULTS_COMMIT, '--code-commit', CODE_COMMIT)
    for tag, stimuli in [('core', None), ('bx-transitive', 'bx-transitive')]:
        extra = ['--stimuli', stimuli] if stimuli else []
        add('scripts/otr_freeze_score.py', '--results', 'results', '--split', 'test0',
            '--set', '70b', '--out', out / 'confirmatory' / f'test0_70b_{tag}.json', *extra)
    extra = ['--wiki-file', wiki_file] if wiki_file else []
    add(ANALYSIS / 'extra_tables.py', '--results', 'results', '--out', tables, *extra)
    add(ANALYSIS / 'dev_intervals.py', '--results', 'results', '--out', tables, '--figures', figures)
    for script in ['c2_slot_audit.py', 'figures_seven.py', 'figures_paper.py',
                   'fig_otr17_role_direction.py', 'fig_otr18_geometry.py',
                   'fig_otr18_progression.py', 'fig_otr18_compass.py']:
        add(ANALYSIS / script, '--results', 'results', '--out', out)
    add(ANALYSIS / 'c3_selection_control.py', '--results', 'results', '--out', tables)
    add(ANALYSIS / 'paper_numbers.py', '--results', 'results', '--out', tables)
    add(ANALYSIS / 'fullsentence_addendum.py', '--out', out)
    add(ANALYSIS / 'sp_battery.py', '--out', tables)
    add(ANALYSIS / 'fig_frontpage.py', '--tables', tables, '--out', figures)
    add(ANALYSIS / 'prepare_paper_data.py', '--tables', tables)
    add(ANALYSIS / 'paper_tables.py', '--tables', tables, '--out', tables / 'paper')
    for split in ['dev', 'test1']:
        add('scripts/otr19_score.py', '--results', f'results/knockout_{split}', '--out', tables)
    add(ANALYSIS / 'current_tables.py', '--tables', tables, '--out', tables / 'paper')
    add(ANALYSIS / 'otr20_summary.py', '--results', 'results/attention_dev',
        '--tables', tables, '--figures', figures)
    add('papers/order-to-role/supplementary/analysis/build_supplement.py',
        '--results', 'results', '--code', '.', '--main-results', out,
        '--out', out / 'supplementary', '--results-commit', RESULTS_COMMIT,
        '--code-commit', CODE_COMMIT)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='Build destination outside this checkout')
    parser.add_argument('--wiki-file', type=Path, help='Optional local WIKI-ROLES item file for the verb split')
    parser.add_argument('--dry-run', action='store_true', help='Show the commands without running them')
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    if out == REPO or REPO in out.parents:
        parser.error('--out must be outside the checkout to preserve archived and committed outputs')
    wiki = args.wiki_file.expanduser().resolve() if args.wiki_file else None
    if wiki is not None and not wiki.is_file():
        parser.error(f'WIKI-ROLES item file not found: {wiki}')
    jobs = commands(out, wiki)
    for index, command in enumerate(jobs, 1):
        print(f'[{index}/{len(jobs)}] {subprocess.list2cmdline(command)}', flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=REPO, check=True)
    if not args.dry_run:
        print(f'Finished. Rebuilt files are in {out}', flush=True)
        if wiki is None:
            print('WIKI-ROLES verb-split table omitted: supply --wiki-file to rebuild it.', flush=True)


if __name__ == '__main__':
    main()
