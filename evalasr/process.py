#!/usr/bin/env python
import dataclasses
from itertools import chain

from evalasr.scorer import _score_outputs, process_lines
from evalasr.models import EvalConfig, EvaluationResult, OutputFormat, OutputHandles
from evalasr.output import (
    _build_output_summary,
    _merge_multilines,
    print_detailed_stats,
)

__all__ = [
    'EvalConfig',
    'EvaluationResult',
    'OutputFormat',
    'OutputHandles',
    'process_lines',
    'process_output',
    'process_multiple_outputs',
    'process_multiple_hyp_outputs',
    '_compute',
    '_score_outputs',
    '_build_output_summary',
]


def _compute(ref_utts, hyp_utts, config: EvalConfig) -> EvaluationResult:
    """Compute all metrics for one ref/hyp pair. Pure: no I/O, no side effects."""
    effective_skip_detailed = config.skip_detailed or config.output_format == OutputFormat.json
    if effective_skip_detailed != config.skip_detailed:
        config = dataclasses.replace(config, skip_detailed=effective_skip_detailed)

    multilines, error_stats, group_stats = _score_outputs(ref_utts, hyp_utts, config)

    if not config.use_chardiff and not config.oracle_wer:
        s = sum(v for v in chain(error_stats.ins.values(), error_stats.dels.values(), error_stats.subs.values()))
        assert s == error_stats.total_cost, f'{s} {error_stats.total_cost}'

    semdist_per_utt = None
    semdist_agg = None
    if config.semantic_distance:
        from evalasr.semantic_distance import compute_semdist
        semdist_result, semdist_per_utt = compute_semdist(ref_utts, hyp_utts)
        if semdist_result is not None:
            semdist_agg = semdist_result.get('semdist')

    return EvaluationResult(
        error_stats=error_stats,
        alignments=multilines,
        config=config,
        group_stats=group_stats,
        semdist_per_utt=semdist_per_utt,
        semdist_agg=semdist_agg,
    )


def process_output(ref_utts, hyp_utts, handles: OutputHandles, config: EvalConfig, *,
                   ref_file=None, hyp_file=None, simple_entity_details_fh=None) -> EvaluationResult:
    from evalasr.reporter import render
    result = _compute(ref_utts, hyp_utts, config)
    render(result, handles, ref_file=ref_file, hyp_file=hyp_file,
           simple_entity_details_fh=simple_entity_details_fh)
    return result


def process_multiple_outputs(ref_utts, hypa_utts, hypb_utts, handles: OutputHandles, config: EvalConfig, *,
                             ref_file, file_a, file_b, usecolor=False):
    import shutil
    terminal_width = config.terminal_width
    if terminal_width is None:
        terminal_width, _ = shutil.get_terminal_size()
        terminal_width = 120 if terminal_width >= 120 else terminal_width

    compare_config = EvalConfig(use_chardiff=config.use_chardiff, terminal_width=terminal_width, nocolor=False)
    nocolor_config = dataclasses.replace(compare_config, nocolor=True, skip_detailed=True)

    multilines_ref_hypa, error_stats_ref_hypa = process_lines(
        ref_utts, hypa_utts, compare_config, {}, fullprint=True,
    )
    multilines_ref_hypb, error_stats_ref_hypb = process_lines(
        ref_utts, hypb_utts, compare_config, {}, fullprint=True,
    )
    _, error_stats_hypa_hypb = process_lines(
        hypa_utts, hypb_utts, nocolor_config, {},
    )

    merged_multiline = _merge_multilines(multilines_ref_hypa, multilines_ref_hypb, terminal_width, usecolor)
    handles.alignments.write(f'Per utt details, order is "{ref_file}", "{file_a}", "{file_b}":\n')
    for utt, multiline in zip(error_stats_ref_hypa.utts, merged_multiline):
        handles.alignments.write(f'{utt}\n')
        for lines in multiline.iter_construct():
            for line in lines:
                handles.alignments.write(f'{line}\n')

    ins_count = sum(error_stats_ref_hypa.ins.values())
    del_count = sum(error_stats_ref_hypa.dels.values())
    sub_count = sum(error_stats_ref_hypa.subs.values())
    wer = (ins_count + del_count + sub_count) / float(error_stats_ref_hypa.total_count)
    handles.metrics.write(
        f'\nResults with file {file_a}'
        f'\nWER: {100. * wer:.1f} (ins {ins_count}, del {del_count}, sub {sub_count} / {error_stats_ref_hypa.total_count})'
        f'\nSER: {100. * error_stats_ref_hypa.utt_wrong / len(error_stats_ref_hypa.utts):.1f}\n'
    )
    print_detailed_stats(handles.errors, error_stats_ref_hypa.ins, error_stats_ref_hypa.dels,
                         error_stats_ref_hypa.subs, config.num_top_errors, config.freq_sort,
                         error_stats_ref_hypa.word_counts)
    handles.errors.write('---\n')

    ins_count = sum(error_stats_ref_hypb.ins.values())
    del_count = sum(error_stats_ref_hypb.dels.values())
    sub_count = sum(error_stats_ref_hypb.subs.values())
    wer = (ins_count + del_count + sub_count) / float(error_stats_ref_hypb.total_count)
    handles.metrics.write(
        f'\nResults with file {file_b}'
        f'\nWER: {100. * wer:.1f} (ins {ins_count}, del {del_count}, sub {sub_count} / {error_stats_ref_hypb.total_count})'
        f'\nSER: {100. * error_stats_ref_hypb.utt_wrong / len(error_stats_ref_hypb.utts):.1f}\n'
    )
    print_detailed_stats(handles.errors, error_stats_ref_hypb.ins, error_stats_ref_hypb.dels,
                         error_stats_ref_hypb.subs, config.num_top_errors, config.freq_sort,
                         error_stats_ref_hypb.word_counts)
    handles.errors.write('---\n')

    handles.errors.write('\nDifference between outputs:\n')
    print_detailed_stats(handles.errors, error_stats_hypa_hypb.ins, error_stats_hypa_hypb.dels,
                         error_stats_hypa_hypb.subs, config.num_top_errors, config.freq_sort,
                         error_stats_hypa_hypb.word_counts)


def process_multiple_hyp_outputs(ref_utts, hyp_entries, handles: OutputHandles, config: EvalConfig, *,
                                 ref_file=None, simple_entity_details_fh=None):
    from evalasr.reporter import render_multiple
    results = []
    for hyp_file, hyp_utts in hyp_entries:
        result = _compute(ref_utts, hyp_utts, config)
        result.label = str(hyp_file)
        results.append(result)
    render_multiple(results, handles, ref_file=ref_file, simple_entity_details_fh=simple_entity_details_fh)
