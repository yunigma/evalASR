import csv
import json

import regex as re
from loguru import logger
from termcolor import colored

from evalasr.models import ErrorStats, OutputFormat, _pct


def _remove_color(word):
    return re.sub(br'\x1b\[[0-9]{2}m([\p{L}\p{P}]+)\x1b\[0m', br'\1', word.encode()).decode()


def get_color_lengthoffset(word):
    if word.count('\x1b') == 2:
        return 9
    if word.count('\x1b') == 4:
        return 18
    return 0


class MultiLine:
    def __init__(self, terminal_width, num_lines):
        self.line_elements = []
        self.terminal_width = terminal_width
        self.num_lines = num_lines

    def add_lineelement(self, *words):
        self.line_elements.append(words)

    def __len__(self):
        return len(self.line_elements)

    def __getitem__(self, item):
        return self.line_elements[item]

    @staticmethod
    def construct(*lines):
        return [' '.join(line) for line in lines]

    def __repr__(self):
        elems = []
        for le in self.line_elements:
            elems.append('|'.join(w for w in le))
        return '\t'.join(elems)

    def iter_construct(self):
        index = 0
        lines = [[] for _ in range(self.num_lines)]
        written_len = 0
        while index < len(self.line_elements):
            le = self.line_elements[index]
            lengths = [len(_remove_color(w)) for w in le]
            padded_len = max(*lengths)
            if written_len + padded_len > self.terminal_width:
                yield self.construct(*lines)
                lines = [[] for _ in range(self.num_lines)]
                written_len = 0
            written_len += padded_len + 1  # +1 because space will be added
            for i, line in enumerate(lines):
                word = le[i]
                wordlen = padded_len + get_color_lengthoffset(word)
                line.append(f'{word:^{wordlen}}')
            index += 1
        yield self.construct(*lines)


def _merge_multilines(multilines_a, multilines_b, terminal_width, usecolor):
    multilines = []
    for multiline_a, multiline_b in zip(multilines_a, multilines_b):
        multiline = MultiLine(terminal_width, 3)
        idx_a, idx_b = 0, 0
        while idx_a < len(multiline_a) and idx_b < len(multiline_b):
            le_a = multiline_a[idx_a]
            le_b = multiline_b[idx_b]
            hyp_worda = le_a[1]
            hyp_wordb = le_b[1]

            if le_a[0] == le_b[0]:  # ref words match
                refword = le_a[0]
                if refword == hyp_worda and refword == hyp_wordb:
                    multiline.add_lineelement(refword, hyp_worda, hyp_wordb)
                elif not refword:  # double insertion
                    if usecolor:
                        hyp_worda = colored(hyp_worda, 'red', force_color=True)
                        hyp_wordb = colored(hyp_wordb, 'red', force_color=True)
                    multiline.add_lineelement('', hyp_worda, hyp_wordb)
                else:  # hyp1 and/or hyp2 are wrong
                    if usecolor:
                        if refword != hyp_worda and hyp_worda:
                            hyp_worda = colored(hyp_worda, 'red', force_color=True)
                        if refword != hyp_wordb and hyp_wordb:
                            hyp_wordb = colored(hyp_wordb, 'red', force_color=True)
                        refword = colored(refword, 'green', force_color=True)
                    multiline.add_lineelement(refword, hyp_worda, hyp_wordb)
                idx_a += 1
                idx_b += 1
            elif not le_a[0]:  # insertion in a
                if usecolor:
                    hyp_worda = colored(hyp_worda, 'red', force_color=True)
                multiline.add_lineelement('', hyp_worda, '')
                idx_a += 1
            elif not le_b[0]:  # insertion in b
                if usecolor:
                    hyp_wordb = colored(hyp_wordb, 'red', force_color=True)
                multiline.add_lineelement('', '', hyp_wordb)
                idx_b += 1
            else:
                logger.warning('Weird case!! found please report')
                refword = le_a[0] + '|' + le_b[0]
                if usecolor:
                    refword = colored(refword, 'green', force_color=True)
                    if le_a[0] != hyp_worda:
                        hyp_worda = colored(hyp_worda, 'red', force_color=True)
                    if le_b[0] != hyp_wordb:
                        hyp_wordb = colored(hyp_wordb, 'red', force_color=True)
                multiline.add_lineelement(refword, hyp_worda, hyp_wordb)
                idx_a += 1
                idx_b += 1

        while idx_a < len(multiline_a):
            assert idx_b == len(multiline_b)
            le_a = multiline_a[idx_a]
            multiline.add_lineelement(le_a[0], colored(le_a[1], 'red', force_color=True), '')
            idx_a += 1
        while idx_b < len(multiline_b):
            assert idx_a == len(multiline_a)
            le_b = multiline_b[idx_b]
            multiline.add_lineelement(le_b[0], '', colored(le_b[1], 'red', force_color=True))
            idx_b += 1
        multilines.append(multiline)
    return multilines


def print_detailed_stats(fh, ins, dels, subs, num_top_errors, freq_sort, word_counts):
    fh.write('\nInsertions:\n')
    for v, c in sorted(ins.items(), key=lambda x: x[1], reverse=True)[:num_top_errors]:
        fh.write(f'{v}\t{c}\n')
    fh.write('\n')
    fh.write('Deletions (second number is word count total):\n')
    for v, c in sorted(dels.items(), key=lambda x: (x[1] if not freq_sort else x[1] / word_counts[x[0]]),
                       reverse=True)[:num_top_errors]:
        fh.write(f'{v}\t{c}\t{word_counts[v]}\n')
    fh.write('\n')
    fh.write('Substitutions (reference>hypothesis, second number is reference word count total):\n')
    for v, c in sorted(subs.items(),
                       key=lambda x: (x[1] if not freq_sort else (x[1] / word_counts[x[0].split('>')[0].strip()], x[1],)),
                       reverse=True)[:num_top_errors]:
        ref_w = v.split('>')[0].strip()
        fh.write(f'{v}\t{c}\t{word_counts[ref_w]}\n')


def _write_summary_csv(fh, summary, error_stats: ErrorStats):
    """Write a single-row CSV with aggregate test-set metrics."""
    fieldnames = [
        'wer', 'mer', 'ser', 'wip', 'wil', 'semdist',
        'n_ref_entities', 'n_correct_entities',
        'entity_wer', 'non_entity_wer',
        'entity_recall', 'entity_precision', 'entity_f1',
    ]
    writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator='\n')
    writer.writeheader()

    has_entities = bool(error_stats.entity_total)
    writer.writerow({
        'wer': round(summary['wer'], 2),
        'mer': round(summary['mer'], 2),
        'ser': round(summary['ser'], 2),
        'wip': round(summary['wip'], 2),
        'wil': round(summary['wil'], 2),
        'semdist': round(summary['semdist'], 4) if 'semdist' in summary and summary['semdist'] is not None else '',
        'n_ref_entities': error_stats.entity_total if has_entities else '',
        'n_correct_entities': error_stats.entity_correct if has_entities else '',
        'entity_wer': round(error_stats.entity_wer, 2) if has_entities else '',
        'non_entity_wer': round(error_stats.non_entity_wer, 2) if has_entities else '',
        'entity_recall': round(error_stats.entity_recall, 2) if has_entities else '',
        'entity_precision': round(error_stats.entity_precision, 2) if has_entities else '',
        'entity_f1': round(error_stats.entity_f1, 2) if has_entities else '',
    })


def _write_per_utt_csv(fh, per_utt_data, semdist_per_utt=None):
    """Write one row per utterance with per-utt WER, MER, SER, WIP, WIL, SemDist, entity counts."""
    fieldnames = ['utt_id', 'ref', 'hyp', 'wer', 'mer', 'ser', 'wip', 'wil',
                  'semdist', 'n_ref_entities', 'n_correct_entities']
    writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator='\n')
    writer.writeheader()
    for row in per_utt_data:
        ins = row['ins']
        dels = row['dels']
        subs = row['subs']
        correct = row['correct']
        ref_words = row['ref_word_count']
        hyp_words = correct + subs + ins
        errors = ins + dels + subs
        wer = _pct(errors, ref_words)
        mer = _pct(errors, errors + correct)
        ser = 1 if errors > 0 else 0
        wip = _pct(correct ** 2, ref_words * hyp_words)
        wil = round(100.0 - wip, 2)
        semdist = semdist_per_utt.get(row['utt_id']) if semdist_per_utt else None
        writer.writerow({
            'utt_id': row['utt_id'],
            'ref': row['ref'],
            'hyp': row['hyp'],
            'wer': round(wer, 2),
            'mer': round(mer, 2),
            'ser': ser,
            'wip': round(wip, 2),
            'wil': wil,
            'semdist': round(semdist, 4) if semdist is not None else '',
            'n_ref_entities': row['n_ref_entities'],
            'n_correct_entities': row['n_correct_entities'],
        })


def print_substitutions_by_dissimilarity(fh, subs, num_top_errors):
    """Print substitution pairs sorted by normalised character edit distance (ascending).

    Sort key: lev_distance(ref, hyp) / max(len(ref), len(hyp)) * 1.5
    Low scores = the two words are character-level similar.
    """
    from evalasr.aligner import word_lev_distance
    fh.write('\nSubstitutions sorted by character similarity (lev / max_len * 1.5):\n')
    scored = []
    for pair, count in subs.items():
        ref_w, hyp_w = pair.split('>', maxsplit=1)
        max_len = max(len(ref_w), len(hyp_w))
        score = word_lev_distance(ref_w, hyp_w) / max_len * 1.5 if max_len else 0.0
        scored.append((pair, count, score))
    for pair, count, score in sorted(scored, key=lambda x: x[2])[:num_top_errors]:
        fh.write(f'{pair}\t{count}\t{score:.1f}\n')


def print_simple_entity_stats(fh, simple_entity_missed, simple_entity_recognized, num_top_errors):
    fh.write('\nUnrecognized Simple Entities:\n')
    for word, count in sorted(simple_entity_missed.items(), key=lambda x: (-x[1], x[0]))[:num_top_errors]:
        fh.write(f'{word}\t{count}\n')
    fh.write('\nRecognized Simple Entities:\n')
    for word, count in sorted(simple_entity_recognized.items(), key=lambda x: (-x[1], x[0]))[:num_top_errors]:
        fh.write(f'{word}\t{count}\n')


def _build_output_summary(error_stats: ErrorStats, group_stats, *, cer=False,
                          simple_entity_accuracy=False, oov_set=None, keywords=None,
                          entity_list=None):
    summary = {
        'total_ref_words': error_stats.total_count,
        'total_utterances': len(error_stats.utts),
        'wrong_utterances': error_stats.utt_wrong,
        'ins_count': error_stats.ins_count,
        'del_count': error_stats.del_count,
        'sub_count': error_stats.sub_count,
        'correct_count': error_stats.correct_count,
        'wer': error_stats.wer,
        'mer': error_stats.mer,
        'ser': error_stats.ser,
        'wip': error_stats.wip,
        'wil': error_stats.wil,
    }
    if simple_entity_accuracy:
        summary.update(
            simple_entity_accuracy=_pct(error_stats.simple_entity_matches, error_stats.simple_entity_count),
            simple_entity_matches=error_stats.simple_entity_matches,
            simple_entity_count=error_stats.simple_entity_count,
        )
    if cer:
        summary.update(
            cer=error_stats.cer,
            char_error_count=error_stats.char_error_count,
            char_count=error_stats.char_count,
        )
    if oov_set and error_stats.oov_word_count:
        summary.update(
            oov_cer=_pct(error_stats.oov_count_error, error_stats.oov_count_denom),
            oov_wer=_pct(error_stats.oov_word_error, error_stats.oov_word_count),
            oov_char_error_count=error_stats.oov_count_error,
            oov_char_count=error_stats.oov_count_denom,
            oov_word_error_count=error_stats.oov_word_error,
            oov_word_count=error_stats.oov_word_count,
        )
    if keywords:
        recall = (
            error_stats.keywords_predicted / error_stats.keywords_count
            if error_stats.keywords_count else -1.
        )
        precision = (
            error_stats.keywords_predicted / error_stats.keywords_output
            if error_stats.keywords_output else -1.
        )
        if recall >= 0 and precision >= 0:
            f1 = (2 * recall * precision) / (recall + precision) if (recall + precision) else 0.
        else:
            f1 = -1.
        summary.update(
            keyword_recall=recall,
            keyword_precision=precision,
            keyword_f1=f1,
            keyword_predicted_count=error_stats.keywords_predicted,
            keyword_output_count=error_stats.keywords_output,
            keyword_count=error_stats.keywords_count,
        )
    if entity_list:
        summary.update(
            entity_wer=error_stats.entity_wer,
            entity_wer_errors=error_stats.entity_wer_errors,
            entity_wer_words=error_stats.entity_wer_words,
            entity_accuracy=error_stats.entity_accuracy,
            entity_correct=error_stats.entity_correct,
            entity_total=error_stats.entity_total,
            non_entity_wer=error_stats.non_entity_wer,
            non_entity_wer_errors=error_stats.non_entity_wer_errors,
            non_entity_wer_words=error_stats.non_entity_wer_words,
        )
    if group_stats:
        summary['group_stats'] = {
            group: {
                'errors': stats['errors'],
                'count': stats['count'],
                'wer': _pct(stats['errors'], stats['count']),
            }
            for group, stats in group_stats.items()
        }
    return summary


def _build_count_items(counts, num_top_errors, *, sort_key=None, item_builder=None, reverse=True):
    """Convert a count mapping into a top-N JSON-friendly list with optional sorting and item shaping."""
    if sort_key is None:
        sort_key = lambda item: item[1]
    if item_builder is None:
        item_builder = lambda word, count: {'word': word, 'count': count}
    return [
        item_builder(word, count)
        for word, count in sorted(counts.items(), key=sort_key, reverse=reverse)[:num_top_errors]
    ]


def _build_output_payload(ref_file, hyp_file, summary, error_stats: ErrorStats, *,
                          num_top_errors, freq_sort=False, simple_entity_accuracy=False):
    word_counts = error_stats.word_counts
    payload = {
        'reference_file': str(ref_file),
        'hypothesis_file': str(hyp_file),
        'summary': summary,
        'top_errors': {
            'insertions': _build_count_items(error_stats.ins, num_top_errors),
            'deletions': _build_count_items(
                error_stats.dels,
                num_top_errors,
                sort_key=lambda item: (item[1] if not freq_sort else item[1] / word_counts[item[0]]),
                item_builder=lambda word, count: {
                    'word': word,
                    'count': count,
                    'reference_count': word_counts[word],
                },
            ),
            'substitutions': _build_count_items(
                error_stats.subs,
                num_top_errors,
                sort_key=lambda item: (
                    item[1]
                    if not freq_sort else
                    (item[1] / word_counts[item[0].split('>')[0].strip()], item[1],)
                ),
                item_builder=lambda key, count: {
                    'reference': key.split('>', maxsplit=1)[0].strip(),
                    'hypothesis': key.split('>', maxsplit=1)[1],
                    'count': count,
                    'reference_count': word_counts[key.split('>', maxsplit=1)[0].strip()],
                },
            ),
        },
    }
    if simple_entity_accuracy:
        payload['simple_entities'] = {
            'missed': _build_count_items(
                error_stats.simple_entity_missed,
                num_top_errors,
                sort_key=lambda item: (-item[1], item[0]),
                reverse=False,
            ),
            'recognized': _build_count_items(
                error_stats.simple_entity_recognized,
                num_top_errors,
                sort_key=lambda item: (-item[1], item[0]),
                reverse=False,
            ),
        }
    return payload


def _write_json_payload(fh, payload):
    json.dump(payload, fh, indent=2)
    fh.write('\n')


SIMPLE_ENTITY_DETAIL_COLUMNS = [
    'reference_file',
    'hypothesis_file',
    'utt_id',
    'occurrence_index',
    'reference_entity',
    'normalized_reference_entity',
    'hypothesis_output',
    'category',
]


def _add_simple_entity_detail_file_info(ref_file, hyp_file, rows):
    return [
        {'reference_file': str(ref_file), 'hypothesis_file': str(hyp_file), **row}
        for row in rows
    ]


def _write_simple_entity_details_tsv(fh, rows):
    writer = csv.DictWriter(
        fh,
        fieldnames=SIMPLE_ENTITY_DETAIL_COLUMNS,
        delimiter='\t',
        lineterminator='\n',
    )
    writer.writeheader()
    writer.writerows(rows)


def _write_entity_stats_table(fh, entity_stats: dict):
    """Write per-entity WER table sorted by entity WER descending."""
    fh.write('\nEntity breakdown (sorted by entity WER):\n')
    fh.write('entity\tentity_wer\tcorrect/total\n')
    rows = []
    for entity_str, s in entity_stats.items():
        wer = _pct(s['errors'], s['words'])
        rows.append((entity_str, wer, s['correct'], s['total']))
    for entity_str, wer, correct, total in sorted(rows, key=lambda r: -r[1]):
        fh.write(f'{entity_str}\t{wer:.1f}\t{correct}/{total}\n')


def _format_comparison_value(value, decimals=1):
    if value is None:
        return '-'
    return f'{value:.{decimals}f}'


def _write_comparison_table(fh, rows, *, include_cer=False, include_simple_entity_accuracy=False,
                            include_oov=False, include_keywords=False):
    headers = ['file', 'WER', 'SER']
    if include_cer:
        headers.append('CER')
    if include_simple_entity_accuracy:
        headers.append('SimpleEntityAcc')
    if include_oov:
        headers.extend(['OOV CER', 'OOV WER'])
    if include_keywords:
        headers.extend(['Keyword Recall', 'Keyword Precision'])

    fh.write('Comparison:\n')
    fh.write('\t'.join(headers) + '\n')
    for row in rows:
        summary = row['summary']
        values = [row['file'], _format_comparison_value(summary.get('wer')), _format_comparison_value(summary.get('ser'))]
        if include_cer:
            values.append(_format_comparison_value(summary.get('cer')))
        if include_simple_entity_accuracy:
            values.append(_format_comparison_value(summary.get('simple_entity_accuracy')))
        if include_oov:
            values.append(_format_comparison_value(summary.get('oov_cer')))
            values.append(_format_comparison_value(summary.get('oov_wer')))
        if include_keywords:
            values.append(_format_comparison_value(summary.get('keyword_recall'), decimals=2))
            values.append(_format_comparison_value(summary.get('keyword_precision'), decimals=2))
        fh.write('\t'.join(values) + '\n')
