import dataclasses
import shutil

from loguru import logger
from termcolor import colored

from evalasr.aligner import align_words, align_words_ctm, char_edit_distance, oov_char_error

from evalasr.entities import (
    _extract_simple_entity_words,
    _score_entities_in_alignment,
    _score_simple_entities_without_spaces,
)
from evalasr.models import ErrorStats, EvalConfig
from evalasr.output import MultiLine


def _init_group_stats(utt_group_map):
    group_stats = {}
    for group in set(utt_group_map.values()):
        group_stats[group] = {'count': 0, 'errors': 0}
    return group_stats


def process_lines(ref_utts, hyp_utts, config: EvalConfig, group_stats, *,
                  fullprint=False, suppress_warnings=False, simple_entity_words=None):

    error_stats = ErrorStats()
    dct_char = {config.insert_tok: 0, 0: config.insert_tok}
    multilines = []
    if simple_entity_words is None:
        simple_entity_words = set()

    for utt in ref_utts.keys():
        logger.debug('%s' % utt)
        ref = ref_utts[utt]
        is_empty_reference = not len(ref.words)

        if config.oracle_wer:
            hyps = hyp_utts[utt]
            costs = []
            for hyp in hyps:
                _, _, cost = align_words(ref.words, hyp.words, debug=config.debug, use_chardiff=config.use_chardiff)
                costs.append(cost)
            error_stats.total_cost += min(costs)
            error_stats.total_count += len(ref)
            continue

        hyp = hyp_utts.get(utt)
        if hyp is None:
            logger.warning(f'Missing hypothesis for utterance: {utt}')
            continue
        error_stats.utts.append(utt)
        logger.debug('ref: %s' % ref.words)
        logger.debug('hyp: %s' % hyp.words)

        if not config.isctm:
            ref_aligned, hyp_aligned, cost = align_words(ref.words, hyp.words, debug=config.debug, use_chardiff=config.use_chardiff)
        else:
            ref_aligned, hyp_aligned, cost = align_words_ctm(
                ref.words, hyp.words, ref.times, hyp.times, ref.durs, hyp.durs, config.debug, config.insert_tok
            )
        error_stats.total_cost += cost

        error_count = 0
        ref_word_count = 0
        utt_ins = 0
        utt_dels = 0
        utt_subs = 0
        utt_correct = 0
        double_line = MultiLine(config.terminal_width, 2)

        for ref_w, hyp_w in zip(ref_aligned, hyp_aligned):
            if ref_w in config.keywords:
                error_stats.keywords_count += 1
            if hyp_w in config.keywords:
                error_stats.keywords_output += 1
            if ref_w in config.oov_set:
                error_stats.oov_word_count += 1
            if ref_w in simple_entity_words:
                error_stats.simple_entity_count += 1

            if ref_w == hyp_w:
                if hyp_w in config.keywords:
                    error_stats.keywords_predicted += 1
                if ref_w in simple_entity_words:
                    error_stats.simple_entity_matches += 1
                    error_stats.simple_entity_recognized[ref_w] += 1
                double_line.add_lineelement(ref_w, ref_w if fullprint else '')
                error_stats.count_correct_word(ref_w)
                ref_word_count += 1
                utt_correct += 1
            else:
                error_count += 1
                if ref_w in config.oov_set:
                    error_stats.oov_word_error += 1
                if ref_w in simple_entity_words:
                    error_stats.simple_entity_missed[ref_w] += 1
                if ref_w == '<eps>':
                    if fullprint:
                        double_line.add_lineelement('', hyp_w)
                    elif not config.nocolor:
                        double_line.add_lineelement('', colored(hyp_w, 'red', force_color=True))
                    else:
                        double_line.add_lineelement('*', hyp_w.upper())
                    error_stats.count_insertion(hyp_w)
                    utt_ins += 1
                elif hyp_w == '<eps>':
                    if fullprint:
                        double_line.add_lineelement(ref_w, '')
                    elif not config.nocolor:
                        double_line.add_lineelement(colored(ref_w, 'green', force_color=True), '')
                    else:
                        double_line.add_lineelement(ref_w.upper(), '*')
                    ref_word_count += 1
                    error_stats.count_deletion(ref_w)
                    utt_dels += 1
                else:
                    ref_word_count += 1
                    if fullprint:
                        double_line.add_lineelement(ref_w, hyp_w)
                    elif not config.nocolor:
                        double_line.add_lineelement(
                            colored(ref_w, 'green', force_color=True),
                            colored(hyp_w, 'red', force_color=True),
                        )
                    else:
                        double_line.add_lineelement(ref_w.upper(), hyp_w.upper())
                    error_stats.count_substitution(ref_w, hyp_w)
                    utt_subs += 1

        error_stats.total_count += ref_word_count
        if not config.skip_detailed:
            multilines.append(double_line)

        if config.utt_group_map:
            group = config.utt_group_map[utt]
            group_stats[group]['count'] += ref_word_count
            group_stats[group]['errors'] += error_count

        if error_count:
            error_stats.utt_wrong += 1

        error_stats.per_utt_data.append({
            'utt_id': str(utt),
            'ref': ' '.join(str(w) for w in ref.words),
            'hyp': ' '.join(str(w) for w in hyp.words),
            'ins': utt_ins,
            'dels': utt_dels,
            'subs': utt_subs,
            'correct': utt_correct,
            'ref_word_count': ref_word_count,
            'n_ref_entities': 0,
            'n_correct_entities': 0,
        })

        if config.cer:
            def convert_to_char_list(lst):
                new = []
                for i, word in enumerate(lst):
                    new.extend(list(word))
                    if i != len(lst) - 1:
                        new.append(' ')
                return new

            char_ref = convert_to_char_list(ref.words)
            char_hyp = convert_to_char_list(hyp.words)
            dist, ref_len = char_edit_distance(char_ref, char_hyp, dct_char)
            error_stats.char_error_count += dist
            error_stats.char_count += ref_len

        if is_empty_reference:
            continue

        if config.oov_set:
            err, cnt = oov_char_error(ref_aligned, hyp_aligned, config.oov_set)
            error_stats.oov_count_error += err
            error_stats.oov_count_denom += cnt

        if config.entity_list:
            n_ref_ent, n_correct_ent = _score_entities_in_alignment(ref_aligned, hyp_aligned, config.entity_list, error_stats)
            error_stats.per_utt_data[-1]['n_ref_entities'] = n_ref_ent
            error_stats.per_utt_data[-1]['n_correct_entities'] = n_correct_ent

    return multilines, error_stats


def _score_outputs(ref_utts, hyp_utts, config: EvalConfig, *, simple_entity_words=None):
    if config.terminal_width is None:
        terminal_width, _ = shutil.get_terminal_size()
        terminal_width = 120 if terminal_width >= 120 else terminal_width
        config = dataclasses.replace(config, terminal_width=terminal_width)

    if config.simple_entity_accuracy and simple_entity_words is None:
        simple_entity_words = _extract_simple_entity_words(ref_utts)

    group_stats = _init_group_stats(config.utt_group_map)
    multilines, error_stats = process_lines(
        ref_utts,
        hyp_utts,
        config,
        group_stats,
        simple_entity_words=set(),
    )
    if config.simple_entity_accuracy and not config.oracle_wer:
        _score_simple_entities_without_spaces(ref_utts, hyp_utts, simple_entity_words, error_stats)
        utt_entity_counts = {}
        for detail in error_stats.simple_entity_details:
            uid = detail['utt_id']
            if uid not in utt_entity_counts:
                utt_entity_counts[uid] = [0, 0]
            utt_entity_counts[uid][0] += 1
            if detail['category'] == 'match':
                utt_entity_counts[uid][1] += 1
        for row in error_stats.per_utt_data:
            counts = utt_entity_counts.get(row['utt_id'], [0, 0])
            row['n_ref_entities'] = counts[0]
            row['n_correct_entities'] = counts[1]
    return multilines, error_stats, group_stats
