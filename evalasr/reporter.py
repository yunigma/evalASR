"""Rendering functions: write EvaluationResult to file handles or to disk."""
import os
import sys
from typing import List, Optional

from evalasr.models import EvaluationResult, OutputFormat, OutputHandles
from evalasr.output import (
    _add_simple_entity_detail_file_info,
    _build_output_payload,
    _build_output_summary,
    _write_comparison_table,
    _write_entity_stats_table,
    _write_json_payload,
    _write_per_utt_csv,
    _write_simple_entity_details_tsv,
    _write_summary_csv,
    print_detailed_stats,
    print_simple_entity_stats,
    print_substitutions_by_dissimilarity,
)


def render(
    result: EvaluationResult,
    handles: OutputHandles,
    *,
    ref_file=None,
    hyp_file=None,
    simple_entity_details_fh=None,
) -> None:
    """Render a single EvaluationResult to the given output handles."""
    config = result.config
    error_stats = result.error_stats

    summary = _build_output_summary(
        error_stats,
        result.group_stats,
        cer=config.cer,
        simple_entity_accuracy=config.simple_entity_accuracy,
        oov_set=config.oov_set,
        keywords=config.keywords,
        entity_list=config.entity_list,
    )
    if result.semdist is not None:
        summary['semdist'] = result.semdist

    # --- Alignment section ---
    if not config.skip_detailed and not config.oracle_wer:
        if config.nocolor:
            handles.alignments.write(
                f'"{ref_file}" is treated as reference, "{hyp_file}" as hypothesis. Errors are capitalized.\n'
            )
        else:
            handles.alignments.write(
                f'"{ref_file}" is treated as reference (white and green), "{hyp_file}" as hypothesis (white and red).\n'
            )
        handles.alignments.write('Per utt details:\n')
        for utt, multiline in zip(error_stats.utts, result.alignments):
            handles.alignments.write(f'{utt}\n')
            for upper_line, lower_line in multiline.iter_construct():
                handles.alignments.write(f'{upper_line}\n')
                handles.alignments.write(f'{lower_line}\n')

    # --- Oracle WER ---
    if config.oracle_wer:
        if config.output_format == OutputFormat.json:
            _write_json_payload(
                handles.metrics,
                {
                    'reference_file': str(ref_file),
                    'hypothesis_file': str(hyp_file),
                    'summary': {
                        'oracle_wer': error_stats.total_cost / error_stats.total_count,
                        'total_ref_words': error_stats.total_count,
                    },
                },
            )
        else:
            handles.metrics.write(f'Oracle WER: {error_stats.total_cost / error_stats.total_count}\n')
        return

    if simple_entity_details_fh is not None:
        _write_simple_entity_details_tsv(
            simple_entity_details_fh,
            _add_simple_entity_detail_file_info(ref_file, hyp_file, error_stats.simple_entity_details),
        )

    if config.output_format == OutputFormat.json:
        _write_json_payload(
            handles.metrics,
            _build_output_payload(
                ref_file,
                hyp_file,
                summary,
                error_stats,
                num_top_errors=config.num_top_errors,
                freq_sort=config.freq_sort,
                simple_entity_accuracy=config.simple_entity_accuracy,
            ),
        )
        return

    # blank line between alignment and metrics when both go to the same stream
    if not config.skip_detailed and handles.metrics is handles.alignments:
        handles.metrics.write('\n')

    # --- Metrics section ---
    handles.metrics.write(
        f'WER: {summary["wer"]:.1f} '
        f'(ins {summary["ins_count"]}, del {summary["del_count"]}, sub {summary["sub_count"]} / {error_stats.total_count})'
        f'\nMER: {summary["mer"]:.1f}'
        f'\nSER: {summary["ser"]:.1f}'
        f'\nWIP: {summary["wip"]:.1f}'
        f'\nWIL: {summary["wil"]:.1f}\n'
    )
    if 'semdist' in summary and summary['semdist'] is not None:
        handles.metrics.write(f'SemDist: {summary["semdist"]:.4f}\n')
    if config.simple_entity_accuracy:
        handles.metrics.write(
            f'Simple Entity Accuracy: {summary["simple_entity_accuracy"]:.1f} '
            f'({error_stats.simple_entity_matches} / {error_stats.simple_entity_count})\n'
        )
    if 'cer' in summary:
        handles.metrics.write(
            f'CER: {summary["cer"]:.1f} ({error_stats.char_error_count} / {error_stats.char_count})\n'
        )
    if config.oov_set:
        from loguru import logger
        if error_stats.oov_word_count:
            handles.metrics.write(f'OOV CER: {summary["oov_cer"]:.1f}\n')
            handles.metrics.write(f'OOV WER: {summary["oov_wer"]:.1f}\n')
        else:
            logger.error('None of the words in the OOV list file were found in the reference!')
    if config.keywords:
        handles.metrics.write(
            f'Keyword results - recall {summary["keyword_recall"]:.2f} '
            f'- precision {summary["keyword_precision"]:.2f} '
            f'- F1 {summary["keyword_f1"]:.2f}\n'
        )
    if config.entity_list:
        handles.metrics.write(
            f'Entity WER: {summary["entity_wer"]:.1f} '
            f'({error_stats.entity_wer_errors} / {error_stats.entity_wer_words})'
            f' - {error_stats.entity_correct}/{error_stats.entity_total} occurrences fully correct\n'
            f'Non-Entity WER: {summary["non_entity_wer"]:.1f} '
            f'({error_stats.non_entity_wer_errors} / {error_stats.non_entity_wer_words})\n'
            f'Entity Recall: {error_stats.entity_recall:.1f} '
            f'({error_stats.entity_correct}/{error_stats.entity_total})\n'
            f'Entity Precision: {error_stats.entity_precision:.1f} '
            f'({error_stats.entity_correct}/{error_stats.entity_hyp_total})\n'
            f'Entity F1: {error_stats.entity_f1:.1f}\n'
        )
        if error_stats.entity_stats:
            entities_out = handles.entities if handles.entities is not None else handles.metrics
            _write_entity_stats_table(entities_out, error_stats.entity_stats)
    if config.utt_group_map:
        handles.metrics.write('Group WERs:\n')
        for group, stats in summary.get('group_stats', {}).items():
            handles.metrics.write(f'{group}\t{stats["wer"]:.1f}\n')
        handles.metrics.write('\n')

    if handles.per_utt_csv is not None:
        _write_per_utt_csv(handles.per_utt_csv, error_stats.per_utt_data, result.semdist_per_utt)
    if handles.summary_csv is not None:
        _write_summary_csv(handles.summary_csv, summary, error_stats)

    # --- Errors section ---
    if not config.skip_detailed:
        print_detailed_stats(
            handles.errors,
            error_stats.ins,
            error_stats.dels,
            error_stats.subs,
            config.num_top_errors,
            config.freq_sort,
            error_stats.word_counts,
        )
        if config.simple_entity_accuracy:
            print_simple_entity_stats(
                handles.errors,
                error_stats.simple_entity_missed,
                error_stats.simple_entity_recognized,
                config.num_top_errors,
            )
        if error_stats.subs:
            print_substitutions_by_dissimilarity(handles.errors, error_stats.subs, config.num_top_errors)


def render_multiple(
    results: List[EvaluationResult],
    handles: OutputHandles,
    *,
    ref_file=None,
    simple_entity_details_fh=None,
) -> None:
    """Render a comparison table for multiple hypothesis results, then individual details."""
    if not results:
        return
    config = results[0].config

    rows = []
    for result in results:
        summary = _build_output_summary(
            result.error_stats,
            result.group_stats,
            cer=config.cer,
            simple_entity_accuracy=config.simple_entity_accuracy,
            oov_set=config.oov_set,
            keywords=config.keywords,
            entity_list=config.entity_list,
        )
        if result.semdist is not None:
            summary['semdist'] = result.semdist
        rows.append({'file': result.label, 'summary': summary})

    if config.output_format == OutputFormat.json:
        json_rows = []
        for result, row in zip(results, rows):
            json_rows.append(_build_output_payload(
                ref_file,
                result.label,
                row['summary'],
                result.error_stats,
                num_top_errors=config.num_top_errors,
                freq_sort=config.freq_sort,
                simple_entity_accuracy=config.simple_entity_accuracy,
            ))
        _write_json_payload(
            handles.metrics,
            {'reference_file': str(ref_file), 'outputs': json_rows},
        )
        return

    _write_comparison_table(
        handles.metrics,
        rows,
        include_cer=config.cer,
        include_simple_entity_accuracy=config.simple_entity_accuracy,
        include_oov=bool(config.oov_set),
        include_keywords=bool(config.keywords),
    )

    if config.skip_detailed:
        return

    all_entity_detail_rows = []
    for result in results:
        handles.metrics.write(f'\n\nResults with file {result.label}\n')
        if simple_entity_details_fh is not None:
            all_entity_detail_rows.extend(
                _add_simple_entity_detail_file_info(
                    ref_file, result.label, result.error_stats.simple_entity_details
                )
            )
        render(result, handles, ref_file=ref_file, hyp_file=result.label)

    if simple_entity_details_fh is not None and all_entity_detail_rows:
        _write_simple_entity_details_tsv(simple_entity_details_fh, all_entity_detail_rows)


def save_result(
    result: EvaluationResult,
    output_dir: str,
    *,
    ref_file=None,
    hyp_file=None,
) -> None:
    """Write all evaluation output files to output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    has_entities = bool(result.config.entity_list)
    handles = OutputHandles(
        alignments=open(os.path.join(output_dir, 'alignments.txt'), 'w'),
        metrics=open(os.path.join(output_dir, 'metrics.txt'), 'w'),
        errors=open(os.path.join(output_dir, 'errors.txt'), 'w'),
        entities=open(os.path.join(output_dir, 'entities.txt'), 'w') if has_entities else None,
        per_utt_csv=open(os.path.join(output_dir, 'evaluation_per_utt.csv'), 'w'),
        summary_csv=open(os.path.join(output_dir, 'evaluation_summary.csv'), 'w'),
    )
    try:
        render(result, handles, ref_file=ref_file, hyp_file=hyp_file)
    finally:
        handles.close()
