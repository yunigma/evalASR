"""Single point of contact with the texterrors library.

All imports from texterrors are confined to this module. Swapping the
underlying aligner only requires changes here.
"""
from importlib.resources import as_file, files
from typing import List, Tuple

from texterrors.alignment import (
    CPP_WORDS_CONTAINER,
    StringVector,
    align_texts,
    align_texts_ctm,
    convert_to_int,
    get_oov_cer,
    lev_distance,
)


def align_words(ref_words, hyp_words, *, debug: bool = False,
                use_chardiff: bool = False) -> Tuple[list, list, int]:
    """Align two word sequences. Returns (ref_aligned, hyp_aligned, cost)."""
    return align_texts(ref_words, hyp_words, debug=debug, use_chardiff=use_chardiff)


def align_words_ctm(ref_words, hyp_words, ref_times, hyp_times,
                    ref_durs, hyp_durs, debug: bool, insert_tok: str) -> Tuple[list, list, int]:
    """Align CTM-format word sequences. Returns (ref_aligned, hyp_aligned, cost)."""
    return align_texts_ctm(ref_words, hyp_words, ref_times, hyp_times,
                           ref_durs, hyp_durs, debug, insert_tok)


def char_edit_distance(ref_chars: list, hyp_chars: list,
                       dct_char: dict) -> Tuple[int, int]:
    """Return (edit_distance, ref_length) for two character sequences."""
    ref_int, hyp_int = convert_to_int(ref_chars, hyp_chars, dct_char)
    return lev_distance(ref_int, hyp_int), len(ref_int)


def word_lev_distance(word1: str, word2: str) -> int:
    """Character-level Levenshtein distance between two words."""
    return lev_distance(word1, word2)


def oov_char_error(ref_aligned: list, hyp_aligned: list,
                   oov_set: set) -> Tuple[int, int]:
    """Return (error_count, total_count) for OOV characters in an aligned pair."""
    return get_oov_cer(ref_aligned, hyp_aligned, oov_set)


def make_word_container(words: list):
    """Wrap a word list in a StringVector if the C++ container is available."""
    if CPP_WORDS_CONTAINER:
        return StringVector(words)
    return words


def wordlist_path():
    """Context manager that yields the path to the texterrors bundled word-frequency list."""
    return as_file(files('texterrors') / 'data' / 'wordlist')
