from collections import defaultdict
from functools import lru_cache

from evalasr.aligner import align_words, wordlist_path
from evalasr.models import ErrorStats

SIMPLE_ENTITY_COMMON_WORD_LIMIT = 10000


def _score_entities_in_alignment(ref_aligned, hyp_aligned, entity_list, error_stats: ErrorStats):
    """Count entity and non-entity WER for one utterance's alignment.

    When entity spans overlap, the longer entity wins and the shorter is ignored.
    Returns (n_ref_entities, n_correct_entities) for the utterance.
    """
    entity_total_before = error_stats.entity_total
    entity_correct_before = error_stats.entity_correct
    real_ref = [(word, i) for i, word in enumerate(ref_aligned) if word != '<eps>']
    real_ref_words = [w for w, _ in real_ref]

    # Collect all matches (with entity reference), then resolve overlaps by keeping the longest.
    matches = []
    for entity in entity_list:
        n = len(entity)
        for start in range(len(real_ref_words) - n + 1):
            if real_ref_words[start:start + n] == entity:
                matches.append((start, n, entity))

    matches.sort(key=lambda m: -m[1])  # longest first
    covered = set()
    selected = []
    for start, n, entity in matches:
        positions = set(range(start, start + n))
        if not positions & covered:
            selected.append((start, n, entity))
            covered |= positions

    # Score selected (non-overlapping, longest-wins) entity occurrences.
    # Also record each entity's aligned span [first_aligned_idx, last_aligned_idx]
    # so that insertions (ref='<eps>') within the span can be attributed to the entity.
    entity_positions = set()       # real_ref indices covered by a selected entity
    entity_aligned_ranges = []     # (aligned_start, aligned_end) per selected entity
    for start, n, entity in selected:
        entity_str = ' '.join(entity)
        stats = error_stats.entity_stats.setdefault(
            entity_str, {'errors': 0, 'words': 0, 'correct': 0, 'total': 0}
        )
        error_stats.entity_total += 1
        error_stats.entity_wer_words += n
        stats['total'] += 1
        stats['words'] += n
        errors = 0
        for j in range(n):
            aligned_idx = real_ref[start + j][1]
            entity_positions.add(start + j)
            if hyp_aligned[aligned_idx] != ref_aligned[aligned_idx]:
                errors += 1
        error_stats.entity_wer_errors += errors
        stats['errors'] += errors
        if errors == 0:
            error_stats.entity_correct += 1
            stats['correct'] += 1
        entity_aligned_ranges.append(
            (real_ref[start][1], real_ref[start + n - 1][1])
        )

    # Count entity occurrences in hypothesis (for precision), same longest-wins logic.
    real_hyp_words = [word for word in hyp_aligned if word != '<eps>']
    hyp_matches = []
    for entity in entity_list:
        n = len(entity)
        for start in range(len(real_hyp_words) - n + 1):
            if real_hyp_words[start:start + n] == entity:
                hyp_matches.append((start, n))
    hyp_matches.sort(key=lambda m: -m[1])
    hyp_covered = set()
    for start, n in hyp_matches:
        positions = set(range(start, start + n))
        if not positions & hyp_covered:
            error_stats.entity_hyp_total += 1
            hyp_covered |= positions

    # Attribute insertions (ref='<eps>') to entity or non-entity based on
    # whether they fall within an entity's aligned span range.
    for i, ref_w in enumerate(ref_aligned):
        if ref_w == '<eps>' and hyp_aligned[i] != '<eps>':
            if any(a_start <= i <= a_end for a_start, a_end in entity_aligned_ranges):
                error_stats.entity_wer_errors += 1
            else:
                error_stats.non_entity_wer_errors += 1

    # Count substitutions and deletions at non-entity reference word positions.
    for j, (word, aligned_idx) in enumerate(real_ref):
        if j not in entity_positions:
            error_stats.non_entity_wer_words += 1
            if hyp_aligned[aligned_idx] != word:
                error_stats.non_entity_wer_errors += 1

    return (
        error_stats.entity_total - entity_total_before,
        error_stats.entity_correct - entity_correct_before,
    )


def _has_uppercase_evidence(word):
    return any(ch.isupper() for ch in word)


@lru_cache(maxsize=1)
def _load_simple_entity_common_words():
    common_words = set()
    with wordlist_path() as path:
        with open(path, 'r', encoding='utf-8') as fh:
            for idx, line in enumerate(fh):
                if idx >= SIMPLE_ENTITY_COMMON_WORD_LIMIT:
                    break
                parts = line.split()
                if not parts:
                    continue
                common_words.add(parts[0].lower())
    return common_words


def _extract_simple_entity_words(ref_utts):
    """Identify entity-like reference words from casing, common-word filtering, and lowercase reuse.

    A token is kept as a simple entity when it shows uppercase evidence, its lowercase
    form is not in the common-word list, and it does not also appear elsewhere in the
    reference as a lowercase token.
    """
    common_words = _load_simple_entity_common_words()
    lowercase_words = set()
    for utt in ref_utts.values():
        for word in utt.words:
            if _has_uppercase_evidence(word):
                continue
            lowercase_words.add(word.lower())

    entity_words = set()
    for utt in ref_utts.values():
        for word in utt.words:
            if not _has_uppercase_evidence(word):
                continue
            lowered = word.lower()
            if lowered in common_words or lowered in lowercase_words:
                continue
            entity_words.add(lowered)
    return entity_words


def _compact_utt_text(utt, lowercase=False):
    if lowercase:
        return ''.join(word.lower() for word in utt.words)
    return ''.join(utt.words)


def _extract_simple_entity_spans(utt, entity_words, lowercase=False):
    spans = []
    start = 0
    for word in utt.words:
        end = start + len(word)
        entity_word = word.lower() if lowercase else word
        if entity_word in entity_words:
            spans.append((word, entity_word, start, end))
        start = end
    return spans


def _get_aligned_ref_index_map(aligned_ref, compact_ref_len):
    aligned_index_by_ref_char = [None] * compact_ref_len
    ref_char_idx = 0
    for aligned_idx, char in enumerate(aligned_ref):
        if char == '<eps>':
            continue
        aligned_index_by_ref_char[ref_char_idx] = aligned_idx
        ref_char_idx += 1
    assert ref_char_idx == compact_ref_len
    return aligned_index_by_ref_char


def _score_simple_entities_without_spaces(ref_utts, hyp_utts, entity_words, error_stats: ErrorStats):
    error_stats.simple_entity_matches = 0
    error_stats.simple_entity_count = 0
    error_stats.simple_entity_recognized = defaultdict(int)
    error_stats.simple_entity_missed = defaultdict(int)
    error_stats.simple_entity_details = []

    for uttid, ref in ref_utts.items():
        hyp = hyp_utts.get(uttid)
        if hyp is None:
            continue

        entity_spans = _extract_simple_entity_spans(ref, entity_words, lowercase=True)
        if not entity_spans:
            continue

        compact_ref = _compact_utt_text(ref, lowercase=True)
        compact_hyp = _compact_utt_text(hyp, lowercase=True)
        aligned_ref, aligned_hyp, _ = align_words(list(compact_ref), list(compact_hyp), use_chardiff=False)
        aligned_ref_index_map = _get_aligned_ref_index_map(aligned_ref, len(compact_ref))

        for occurrence_index, (ref_entity, entity, start, end) in enumerate(entity_spans, start=1):
            error_stats.simple_entity_count += 1
            aligned_start = aligned_ref_index_map[start]
            aligned_end = aligned_ref_index_map[end - 1]
            aligned_hyp_slice = aligned_hyp[aligned_start:aligned_end + 1]
            matched_hyp = ''.join(char for char in aligned_hyp_slice if char != '<eps>')
            if matched_hyp == entity:
                error_stats.simple_entity_matches += 1
                error_stats.simple_entity_recognized[entity] += 1
                category = 'match'
            else:
                error_stats.simple_entity_missed[entity] += 1
                category = 'deletion' if not matched_hyp else 'substitution'
            error_stats.simple_entity_details.append({
                'utt_id': uttid,
                'occurrence_index': str(occurrence_index),
                'reference_entity': ref_entity,
                'normalized_reference_entity': entity,
                'hypothesis_output': matched_hyp,
                'category': category,
            })
