from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple


OOV_SYM = '<unk>'


def _pct(numerator, denominator):
    return 100. * numerator / float(denominator) if denominator else 0.


@dataclass
class Utt:
    uid: str
    words: object  # StringVector or list
    times: list = None
    durs: list = None

    def __len__(self):
        return len(self.words)


@dataclass
class LineElement:
    words: Tuple[str]


@dataclass
class ErrorStats:
    total_cost: int = 0
    total_count: int = 0
    utts: List[str] = field(default_factory=list)
    utt_wrong: int = 0
    ins: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    dels: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    subs: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    char_error_count: int = 0
    char_count: int = 0
    oov_count_error: int = 0
    oov_count_denom: int = 0
    oov_word_error: int = 0
    oov_word_count: int = 0
    keywords_predicted: int = 0
    keywords_output: int = 0
    keywords_count: int = 0
    simple_entity_matches: int = 0
    simple_entity_count: int = 0
    simple_entity_recognized: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    simple_entity_missed: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    simple_entity_details: List[Dict[str, str]] = field(default_factory=list)
    word_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    correct_count: int = 0
    per_utt_data: List[dict] = field(default_factory=list)
    entity_wer_errors: int = 0
    entity_wer_words: int = 0
    entity_correct: int = 0
    entity_total: int = 0
    entity_hyp_total: int = 0
    non_entity_wer_errors: int = 0
    non_entity_wer_words: int = 0
    entity_stats: dict = field(default_factory=dict)  # entity_str -> {errors, words, correct, total}

    # ------------------------------------------------------------------
    # Mutation methods — all direct dict writes go through here so that
    # callers never need to know which fields are co-updated together.
    # ------------------------------------------------------------------

    def count_correct_word(self, word: str) -> None:
        self.word_counts[word] += 1
        self.correct_count += 1

    def count_insertion(self, word: str) -> None:
        self.ins[word] += 1

    def count_deletion(self, word: str) -> None:
        self.dels[word] += 1
        self.word_counts[word] += 1

    def count_substitution(self, ref_word: str, hyp_word: str) -> None:
        self.subs[f'{ref_word}>{hyp_word}'] += 1
        self.word_counts[ref_word] += 1

    # ------------------------------------------------------------------
    # Computed metrics — derived directly from the accumulated counts.
    # ------------------------------------------------------------------

    @property
    def ins_count(self) -> int:
        return sum(self.ins.values())

    @property
    def del_count(self) -> int:
        return sum(self.dels.values())

    @property
    def sub_count(self) -> int:
        return sum(self.subs.values())

    @property
    def wer(self) -> float:
        return _pct(self.ins_count + self.del_count + self.sub_count, self.total_count)

    @property
    def ser(self) -> float:
        return _pct(self.utt_wrong, len(self.utts))

    @property
    def cer(self) -> float:
        return _pct(self.char_error_count, self.char_count)

    @property
    def entity_recall(self) -> float:
        return _pct(self.entity_correct, self.entity_total)

    @property
    def entity_precision(self) -> float:
        return min(100., _pct(self.entity_correct, self.entity_hyp_total))

    @property
    def entity_f1(self) -> float:
        r, p = self.entity_recall, self.entity_precision
        return 2 * r * p / (r + p) if (r + p) else 0.

    @property
    def entity_wer(self) -> float:
        """WER computed only over words that belong to a named entity span."""
        return _pct(self.entity_wer_errors, self.entity_wer_words)

    @property
    def entity_accuracy(self) -> float:
        """Percentage of entity occurrences transcribed without any error."""
        return _pct(self.entity_correct, self.entity_total)

    @property
    def non_entity_wer(self) -> float:
        """WER computed only over words that do not belong to any named entity span."""
        return _pct(self.non_entity_wer_errors, self.non_entity_wer_words)

    @property
    def mer(self) -> float:
        """Match Error Rate: errors / (errors + correct)."""
        errors = self.ins_count + self.del_count + self.sub_count
        return _pct(errors, errors + self.correct_count)

    @property
    def wip(self) -> float:
        """Word Information Preserved (0–100): correct² / (ref_words * hyp_words) * 100."""
        ref_words = self.total_count                                      # correct + sub + del
        hyp_words = self.correct_count + self.sub_count + self.ins_count  # correct + sub + ins
        denom = ref_words * hyp_words
        return _pct(self.correct_count ** 2, denom)

    @property
    def wil(self) -> float:
        """Word Information Lost (0–100): 100 - WIP."""
        return 100.0 - self.wip


class OutputFormat(str, Enum):
    text = 'text'
    json = 'json'


class NormalisationType(str, Enum):
    wer_default = 'wer_default'
    wer_standardize = 'wer_standardize'


@dataclass
class EvalConfig:
    debug: bool = False
    use_chardiff: bool = False
    isctm: bool = False
    skip_detailed: bool = False
    terminal_width: Optional[int] = None
    oracle_wer: bool = False
    cer: bool = False
    freq_sort: bool = False
    nocolor: bool = True
    insert_tok: str = '<eps>'
    num_top_errors: int = 10
    simple_entity_accuracy: bool = False
    output_format: OutputFormat = OutputFormat.text
    oov_set: Set[str] = field(default_factory=set)
    keywords: Set[str] = field(default_factory=set)
    utt_group_map: Dict[str, str] = field(default_factory=dict)
    entity_list: List = field(default_factory=list)
    semantic_distance: bool = False


@dataclass
class OutputHandles:
    """File handles for the four output streams.

    When writing to stdout all handles point to sys.stdout.
    When writing to a directory each handle is a separate file.
    entities is optional: when None the entity breakdown table is written to metrics.
    """
    alignments: object  # per-utterance alignment table
    metrics: object     # aggregate metric scores
    errors: object      # insertion / deletion / substitution lists
    entities: object = None      # per-entity WER breakdown (optional)
    per_utt_csv: object = None   # evaluation_per_utt.csv (optional)
    summary_csv: object = None   # evaluation_summary.csv (optional)

    def close(self):
        import sys
        for fh in (self.alignments, self.metrics, self.errors, self.entities, self.per_utt_csv, self.summary_csv):
            if fh is not None and fh is not sys.stdout:
                fh.close()


@dataclass
class EvaluationResult:
    """All computed data from a single evaluation run.

    Returned by Evaluator.evaluate() and Evaluator.evaluate_files(). Holds all
    counts and metrics; never performs I/O on its own unless .save() is called.
    """
    error_stats: ErrorStats
    alignments: list              # list[MultiLine]; empty when skip_detailed=True
    config: EvalConfig
    group_stats: Dict[str, dict] = field(default_factory=dict)
    semdist_per_utt: Optional[Dict[str, float]] = None
    semdist_agg: Optional[float] = None
    label: Optional[str] = None

    # --- Core metrics (delegate to error_stats) ---

    @property
    def wer(self) -> float:
        return self.error_stats.wer

    @property
    def mer(self) -> float:
        return self.error_stats.mer

    @property
    def ser(self) -> float:
        return self.error_stats.ser

    @property
    def wip(self) -> float:
        return self.error_stats.wip

    @property
    def wil(self) -> float:
        return self.error_stats.wil

    @property
    def cer(self) -> Optional[float]:
        return self.error_stats.cer if self.config.cer else None

    @property
    def semdist(self) -> Optional[float]:
        return self.semdist_agg

    @property
    def entity_wer(self) -> Optional[float]:
        return self.error_stats.entity_wer if self.config.entity_list else None

    @property
    def entity_recall(self) -> Optional[float]:
        return self.error_stats.entity_recall if self.config.entity_list else None

    @property
    def entity_precision(self) -> Optional[float]:
        return self.error_stats.entity_precision if self.config.entity_list else None

    @property
    def entity_f1(self) -> Optional[float]:
        return self.error_stats.entity_f1 if self.config.entity_list else None

    @property
    def per_utt(self) -> List[dict]:
        return self.error_stats.per_utt_data

    def to_dict(self) -> dict:
        """Return a clean, JSON-serializable dict of all computed metrics."""
        es = self.error_stats
        d: dict = {
            'wer': round(self.wer, 4),
            'mer': round(self.mer, 4),
            'ser': round(self.ser, 4),
            'wip': round(self.wip, 4),
            'wil': round(self.wil, 4),
            'total_ref_words': es.total_count,
            'total_utterances': len(es.utts),
            'insertions': es.ins_count,
            'deletions': es.del_count,
            'substitutions': es.sub_count,
        }
        if self.config.cer and self.cer is not None:
            d['cer'] = round(self.cer, 4)
        if self.semdist is not None:
            d['semdist'] = round(self.semdist, 6)
        if self.config.entity_list:
            d.update({
                'entity_wer': round(es.entity_wer, 4),
                'entity_recall': round(es.entity_recall, 4),
                'entity_precision': round(es.entity_precision, 4),
                'entity_f1': round(es.entity_f1, 4),
                'n_ref_entities': es.entity_total,
                'n_correct_entities': es.entity_correct,
            })
        if self.group_stats:
            d['group_stats'] = {
                group: {
                    'wer': round(_pct(s['errors'], s['count']), 4),
                    'count': s['count'],
                    'errors': s['errors'],
                }
                for group, s in self.group_stats.items()
            }
        return d

    def to_dataframe(self):
        """Return per-utterance data as a pandas DataFrame.

        Each row is one utterance with columns: utt_id, ref, hyp, wer, mer,
        ser, wip, wil, ins, dels, subs, correct, ref_word_count,
        n_ref_entities, n_correct_entities, and semdist (when available).
        """
        import pandas as pd
        from evalasr.models import _pct

        rows = []
        for row in self.error_stats.per_utt_data:
            ins = row['ins']
            dels = row['dels']
            subs = row['subs']
            correct = row['correct']
            ref_words = row['ref_word_count']
            hyp_words = correct + subs + ins
            errors = ins + dels + subs
            entry = {
                **row,
                'wer': _pct(errors, ref_words),
                'mer': _pct(errors, errors + correct),
                'ser': 1 if errors > 0 else 0,
                'wip': _pct(correct ** 2, ref_words * hyp_words),
                'wil': round(100.0 - _pct(correct ** 2, ref_words * hyp_words), 6),
            }
            if self.semdist_per_utt is not None:
                entry['semdist'] = self.semdist_per_utt.get(row['utt_id'])
            rows.append(entry)
        return pd.DataFrame(rows)

    def save(self, output_dir: str) -> None:
        """Write all evaluation output files to output_dir."""
        from evalasr.reporter import save_result
        save_result(self, output_dir)
