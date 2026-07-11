from collections import defaultdict
from typing import Dict, Set, Union

from loguru import logger
from evalasr.aligner import make_word_container
from evalasr.models import OOV_SYM, Utt

from evalasr import text_transforms as tr
from evalasr.normalisations import wer_default, _apply_transform

TRANSFORMATION_TYPE = wer_default

def read_ref_file(ref_f: str,
                  isark: bool,
                  reference_transform: Union[tr.Compose, tr.AbstractTransform] = TRANSFORMATION_TYPE) -> Dict[str, Utt]:
    ref_utts = {}
    with open(ref_f) as fh:
        for i, line in enumerate(fh):
            if isark:
                utt, *words = line.split()
                assert utt not in ref_utts, 'There are repeated utterances in reference file! Exiting'
                transformed_words = _apply_transform(' '.join(words), reference_transform, is_reference=True)[0]
                ref_utts[utt] = Utt(utt, make_word_container(transformed_words))
            else:
                words = line.split()
                i = str(i)
                transformed_words = _apply_transform(' '.join(words), reference_transform, is_reference=True)[0]
                ref_utts[i] = Utt(i, make_word_container(transformed_words))
    return ref_utts


def read_hyp_file(hyp_f: str,
                  isark: bool,
                  oracle_wer: bool,
                  hypothesis_transform: Union[tr.Compose, tr.AbstractTransform] = TRANSFORMATION_TYPE):
    hyp_utts = {} if not oracle_wer else defaultdict(list)
    with open(hyp_f) as fh:
        for i, line in enumerate(fh):
            if isark:
                utt, *raw = line.split()
                transformed_words = _apply_transform(' '.join(raw), hypothesis_transform, is_reference=False)[0]
                words = make_word_container([w for w in transformed_words if w != OOV_SYM])
                if not oracle_wer:
                    hyp_utts[utt] = Utt(utt, words)
                else:
                    hyp_utts[utt].append(Utt(utt, words))
            else:
                raw = line.split()
                i = str(i)
                transformed_words = _apply_transform(' '.join(raw), hypothesis_transform, is_reference=False)[0]
                words = make_word_container([w for w in transformed_words if w != OOV_SYM])
                hyp_utts[i] = Utt(i, words)
    return hyp_utts


def read_ctm_file(f: str,
                  hypothesis_transform: Union[tr.Compose, tr.AbstractTransform] = TRANSFORMATION_TYPE) -> Dict[str, Utt]:
    """ Assumes first field is utt and last three fields are word, time, duration """
    utt_to_wordtimes = defaultdict(list)
    with open(f) as fh:
        for line in fh:
            utt, *_, time, dur, word = line.split()
            utt_to_wordtimes[utt].append((word, float(time), float(dur)))
    utts = {}
    for utt, wordtimes in utt_to_wordtimes.items():
        words, times, durs = zip(*wordtimes)
        transformed_words = _apply_transform(' '.join(words), hypothesis_transform, is_reference=False)[0]
        utts[utt] = Utt(utt, make_word_container(transformed_words), list(times), list(durs))
    return utts


def extract_named_entities_spacy(ref_utts: Dict[str, Utt],
                                  target_labels: Set[str] = None) -> list:
    """Extract unique named entity word sequences from reference utterances using spaCy.

    Requires: pip install spacy && python -m spacy download en_core_web_sm
    Returns a deduplicated list of entity word sequences (same format as read_entity_list_file).

    Args:
        target_labels: spaCy NER labels to keep. Defaults to {"PERSON", "ORG", "GPE"}.
    """
    if target_labels is None:
        target_labels = {"PERSON", "ORG", "GPE"}

    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
    except ImportError:
        raise RuntimeError('spaCy is not installed. Run: pip install spacy')
    except OSError:
        raise RuntimeError('spaCy model not found. Run: python -m spacy download en_core_web_sm')

    entity_set = set()
    for utt in ref_utts.values():
        text = ' '.join(str(w) for w in utt.words)
        doc = nlp(text)
        for ent in doc.ents:
            if ent.label_ in target_labels:
                words = tuple(ent.text.lower().split())
                if words:
                    entity_set.add(words)

    return [list(e) for e in sorted(entity_set)]


def read_entity_list_file(entity_f: str) -> list:
    """Read named-entity list file. Each line is one entity (single or multi-word)."""
    entities = []
    if entity_f:
        with open(entity_f) as fh:
            for line in fh:
                words = line.strip().split()
                if words:
                    entities.append(words)
    return entities


def read_keyword_file(keywords_f: str) -> Set[str]:
    keywords = set()
    if keywords_f:
        for line in open(keywords_f):
            assert len(line.split()) == 1, 'A keyword must be a single word!'
            keywords.add(line.strip())
    return keywords


def read_utt_group_map(utt_group_map_f: str) -> Dict[str, str]:
    utt_group_map = {}
    if utt_group_map_f:
        for line in open(utt_group_map_f):
            uttid, group = line.split(maxsplit=1)
            utt_group_map[uttid] = group.strip()
    return utt_group_map


def load_oov_set(oov_list_f: str, use_chardiff: bool) -> Set[str]:
    oov_set = set()
    if oov_list_f:
        if not use_chardiff:
            logger.warning(
                'Because you are using standard alignment (not `-use_chardiff`) the alignments could be suboptimal\n'
                ' which will lead to the OOV-CER being slightly wrong. Use `-use_chardiff` for better alignment, ctm based for the best.'
            )
        with open(oov_list_f) as fh_oov:
            for line in fh_oov:
                oov_set.add(line.split()[0])
    return oov_set


def read_files(ref_f: str, hyp_f: str, isark: bool, isctm: bool,
               keywords_f: str, utt_group_map_f: str, oracle_wer: bool,
               transform=TRANSFORMATION_TYPE):
    if not isctm:
        ref_utts = read_ref_file(ref_f, isark, reference_transform=transform)
        hyp_utts = read_hyp_file(hyp_f, isark, oracle_wer, hypothesis_transform=transform)
    else:
        ref_utts = read_ctm_file(ref_f, hypothesis_transform=transform)
        hyp_utts = read_ctm_file(hyp_f, hypothesis_transform=transform)
    return ref_utts, hyp_utts, read_keyword_file(keywords_f), read_utt_group_map(utt_group_map_f)
