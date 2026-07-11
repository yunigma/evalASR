#!/usr/bin/env python
import os
import sys
from typing import List, Optional

import typer
from loguru import logger

from evalasr.evaluator import Evaluator
from evalasr.io import (
    extract_named_entities_spacy,
    load_oov_set,
    read_entity_list_file,
    read_keyword_file,
    read_ref_file,
    read_utt_group_map,
)
from evalasr.models import NormalisationType, OutputFormat, OutputHandles
from evalasr.normalisations import get_transform
from evalasr.reporter import render, render_multiple, save_result


def _old_interface_message(ref_file, hyp_files, outf_candidate):
    hyp_args = ' '.join(hyp_files[:-1]) if len(hyp_files) > 1 else hyp_files[0]
    return (
        f'Input file not found: {outf_candidate}\n'
        'It looks like you may be using the old CLI interface where the output file was positional.\n'
        f'Use -o/--out instead, for example:\n  texterrors {ref_file} {hyp_args} -o {outf_candidate}\n'
        'If this was meant to be a hypothesis file, check that the path exists.'
    )


def _validate_cli_paths(ref_file, hyp_files, outf):
    if not os.path.exists(ref_file):
        raise typer.BadParameter(f'Input file not found: {ref_file}', param_hint='ref_file')
    if len(hyp_files) > 1 and not outf and not os.path.exists(hyp_files[-1]):
        raise typer.BadParameter(_old_interface_message(ref_file, hyp_files, hyp_files[-1]), param_hint='hyp_files')
    for hyp_file in hyp_files:
        if not os.path.exists(hyp_file):
            raise typer.BadParameter(f'Input file not found: {hyp_file}', param_hint='hyp_files')


def _validate_cli_options(hyp_files, isark, isctm, oracle_wer, simple_entity_details_out):
    if not oracle_wer:
        return
    if len(hyp_files) != 1:
        raise typer.BadParameter('Oracle WER mode only supports a single hypothesis input.', param_hint='hyp_files')
    if not isark or isctm:
        raise typer.BadParameter('Oracle WER requires `--isark` and does not support `--isctm`.')
    if simple_entity_details_out:
        raise typer.BadParameter(
            '`--entity-details` is not supported with `--oracle-wer`.',
            param_hint='simple_entity_details_out',
        )


def _run_cli(ref_file, hyp_files, outf='', oov_list_f='', isark=False, isctm=False,
             use_chardiff=False, cer=False, debug=False, skip_detailed=False, keywords_f='',
             freq_sort=False, oracle_wer=False, utt_group_map_f='', usecolor=False,
             num_top_errors=10, simple_entity_accuracy=False, output_format=OutputFormat.text,
             simple_entity_details_out='', entities_f='', entities_eval=False,
             normalisation=NormalisationType.wer_default, semantic_distance=False):
    """EvalASR is a python tool for computing the different evaluation metrics of ASR systems,
    including word-error-rate, caracter-error-rate, match-error-rate, word-information-lost,
    word-information-preserved, as well as evaluation on out-of-vacabulary words, keywords, and
    entities (WER, recal, precision, F1). To use this CLI, store the reference and hypothesis
    sentences in a text file, where each sentence is delimited by a new-line character.
    """
    output_format = OutputFormat(output_format)
    _validate_cli_paths(ref_file, hyp_files, outf)
    if simple_entity_details_out:
        simple_entity_accuracy = True
    _validate_cli_options(hyp_files, isark, isctm, oracle_wer, simple_entity_details_out)

    logger.remove()
    logger.add(sys.stderr, level='DEBUG' if debug else 'INFO')

    if oracle_wer:
        skip_detailed = True
        if use_chardiff:
            logger.warning(
                'You probably would prefer running without `-use_chardiff`, '
                'the WER will be slightly better for the cost of a worse alignment'
            )

    transform = get_transform(normalisation)
    oov_set = load_oov_set(oov_list_f, use_chardiff)
    entity_list = read_entity_list_file(entities_f)
    keywords = read_keyword_file(keywords_f)
    utt_group_map = read_utt_group_map(utt_group_map_f)

    if entities_eval and not entity_list:
        ref_utts_for_ner = read_ref_file(ref_file, isark, reference_transform=transform)
        entity_list = extract_named_entities_spacy(ref_utts_for_ner)
        logger.info(f'Extracted {len(entity_list)} unique named entities via spaCy.')

    ev = Evaluator(
        cer=cer,
        semantic_distance=semantic_distance,
        entity_list=entity_list,
        simple_entity_accuracy=simple_entity_accuracy,
        normalisation=normalisation,
        use_chardiff=use_chardiff,
        oov_set=oov_set,
        keywords=keywords,
        utt_group_map=utt_group_map,
        num_top_errors=num_top_errors,
        freq_sort=freq_sort,
        skip_detailed=skip_detailed,
        nocolor=not usecolor,
        debug=debug,
    )
    # oracle_wer is not exposed on Evaluator (niche CLI mode); set it directly on config
    if oracle_wer:
        import dataclasses
        ev.config = dataclasses.replace(ev.config, oracle_wer=True, terminal_width=120)
    else:
        import dataclasses
        ev.config = dataclasses.replace(ev.config, output_format=output_format, terminal_width=120)

    simple_entity_details_fh = open(simple_entity_details_out, 'w') if simple_entity_details_out else None
    try:
        if outf:
            # --- Output to directory ---
            if len(hyp_files) == 1:
                result = ev.evaluate_files(ref_file, hyp_files[0], isark=isark, isctm=isctm)
                save_result(result, outf, ref_file=ref_file, hyp_file=hyp_files[0])
            else:
                results = ev.evaluate_files_multiple(ref_file, hyp_files, isark=isark, isctm=isctm)
                os.makedirs(outf, exist_ok=True)
                has_entities = bool(entity_list)
                handles = OutputHandles(
                    alignments=open(os.path.join(outf, 'alignments.txt'), 'w'),
                    metrics=open(os.path.join(outf, 'metrics.txt'), 'w'),
                    errors=open(os.path.join(outf, 'errors.txt'), 'w'),
                    entities=open(os.path.join(outf, 'entities.txt'), 'w') if has_entities else None,
                    per_utt_csv=open(os.path.join(outf, 'evaluation_per_utt.csv'), 'w'),
                    summary_csv=open(os.path.join(outf, 'evaluation_summary.csv'), 'w'),
                )
                try:
                    render_multiple(results, handles, ref_file=ref_file,
                                    simple_entity_details_fh=simple_entity_details_fh)
                finally:
                    handles.close()
        else:
            # --- Output to stdout ---
            handles = OutputHandles(alignments=sys.stdout, metrics=sys.stdout, errors=sys.stdout)
            if len(hyp_files) == 1:
                result = ev.evaluate_files(ref_file, hyp_files[0], isark=isark, isctm=isctm)
                render(result, handles, ref_file=ref_file, hyp_file=hyp_files[0],
                       simple_entity_details_fh=simple_entity_details_fh)
            else:
                results = ev.evaluate_files_multiple(ref_file, hyp_files, isark=isark, isctm=isctm)
                render_multiple(results, handles, ref_file=ref_file,
                                simple_entity_details_fh=simple_entity_details_fh)
    finally:
        if simple_entity_details_fh is not None:
            simple_entity_details_fh.close()


app = typer.Typer(
    add_completion=False,
    context_settings={'help_option_names': ['-h', '--help']},
    pretty_exceptions_enable=False,
)


@app.command()
def run(
    ref_file: str = typer.Argument(..., help='Reference text.'),
    hyp_files: List[str] = typer.Argument(..., help='One or more hypothesis files.'),
    out: Optional[str] = typer.Option(None, '--out', '-o', help='Output directory. Creates alignments.txt, metrics.txt, errors.txt, and optionally entities.txt.'),
    oov_list_f: str = typer.Option('', '--oov-list-f', help='List of OOVs.'),
    isark: bool = typer.Option(False, '--isark', help='Text files start with utterance ID.'),
    isctm: bool = typer.Option(False, '--isctm', help='Text files start with utterance ID and end with word, time, duration.'),
    use_chardiff: bool = typer.Option(False, '--use-chardiff', help='Use character lev distance for better alignment in exchange for slightly higher WER.'),
    cer: bool = typer.Option(False, '--cer', help='Calculate CER.'),
    debug: bool = typer.Option(False, '--debug', '-d', help='Print debug messages, will write cost matrix to summedcost.'),
    skip_detailed: bool = typer.Option(False, '--skip-detailed', '-s', help='No per utterance output.'),
    keywords_f: str = typer.Option('', '--keywords-f', '--keywords-list-f', help='Will filter out non keyword reference words.'),
    freq_sort: bool = typer.Option(False, '--freq-sort', help='Turn on sorting del/sub errors by frequency (default is by count).'),
    oracle_wer: bool = typer.Option(False, '--oracle-wer', help='Hyp file should have multiple hypothesis per utterance, lowest edit distance will be used for WER.'),
    utt_group_map_f: str = typer.Option('', '--utt-group-map', '--utt-group-map-f', help='Should be a file which maps uttids to group, WER will be output per group.'),
    usecolor: bool = typer.Option(False, '--usecolor', '-c', help='Show detailed output with color (use less -R). Red/white is reference, Green/white model output.'),
    num_top_errors: int = typer.Option(30, '--num-top-errors', help='Number of errors to show per type in detailed output.'),
    simple_entity_accuracy: bool = typer.Option(False, '--simple-entity-accuracy', '-w', help='Use simple entity accuracy from reference-side casing cues, matching with whitespace ignored.'),
    simple_entity_details_out: str = typer.Option('', '--entity-details', help='Optional TSV file with one row per entity occurrence and normalized compact model output.'),
    output_format: OutputFormat = typer.Option(OutputFormat.text, '--output-format', help='Output format. JSON contains only aggregate statistics and top-error summaries.'),
    entities_f: str = typer.Option('', '--entities-f', help='File with named entities (one per line, single or multi-word) for entity-specific WER.'),
    entities_eval: bool = typer.Option(False, '--entities-eval', help='Auto-extract named entities from reference using spaCy (en_core_web_sm) when --entities-f is not provided.'),
    normalisation: NormalisationType = typer.Option(NormalisationType.wer_default, '--normalisation', help='Text normalisation applied before scoring. wer_default: strip and split. wer_standardize: also lowercase, expand contractions, remove non-words.'),
    semantic_distance: bool = typer.Option(False, '--semantic-distance', '--semdist', help='Compute SemDist using intfloat/multilingual-e5-large sentence embeddings. Requires speechbrain and sentence-transformers.'),
):
    _run_cli(
        ref_file=ref_file,
        hyp_files=hyp_files,
        outf=out or '',
        oov_list_f=oov_list_f,
        isark=isark,
        isctm=isctm,
        use_chardiff=use_chardiff,
        cer=cer,
        debug=debug,
        skip_detailed=skip_detailed,
        keywords_f=keywords_f,
        freq_sort=freq_sort,
        oracle_wer=oracle_wer,
        utt_group_map_f=utt_group_map_f,
        usecolor=usecolor,
        num_top_errors=num_top_errors,
        simple_entity_accuracy=simple_entity_accuracy,
        output_format=output_format,
        simple_entity_details_out=simple_entity_details_out,
        entities_f=entities_f,
        entities_eval=entities_eval,
        normalisation=normalisation,
        semantic_distance=semantic_distance,
    )


def cli():
    app()


if __name__ == "__main__":
    cli()
