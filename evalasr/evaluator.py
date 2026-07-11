"""Public API for ASR evaluation."""
import dataclasses
from typing import Dict, List, Optional, Tuple

from evalasr.models import EvalConfig, EvaluationResult, NormalisationType
from evalasr.normalisations import get_transform


def _strings_to_utts(
    texts: List[str],
    transform,
    is_reference: bool,
    utt_ids: Optional[List[str]] = None,
) -> Dict:
    from evalasr.aligner import make_word_container
    from evalasr.normalisations import _apply_transform
    from evalasr.models import Utt

    ids = utt_ids if utt_ids is not None else [str(i) for i in range(len(texts))]
    result = {}
    for uid, text in zip(ids, texts):
        words = _apply_transform(text, transform, is_reference=is_reference)[0]
        result[uid] = Utt(uid, make_word_container(words))
    return result


class Evaluator:
    """Evaluates ASR hypotheses against references.

    Holds configuration and exposes three evaluate methods:
      - evaluate()        — takes plain Python lists of strings
      - evaluate_files()  — reads from text/ark/CTM files
      - evaluate_multiple() — evaluates N hypothesis sets against one reference

    Example::

        ev = Evaluator(cer=True, entity_list=[["Google"], ["Apple"]])
        result = ev.evaluate(refs=["hello world"], hyps=["helo world"])
        print(result.wer)
        result.save("/output/dir")
    """

    def __init__(
        self,
        *,
        cer: bool = False,
        semantic_distance: bool = False,
        entity_list: Optional[List] = None,
        simple_entity_accuracy: bool = False,
        normalisation: NormalisationType = NormalisationType.wer_default,
        use_chardiff: bool = False,
        oov_set: Optional[set] = None,
        keywords: Optional[set] = None,
        utt_group_map: Optional[Dict[str, str]] = None,
        num_top_errors: int = 10,
        freq_sort: bool = False,
        skip_detailed: bool = False,
        nocolor: bool = True,
        debug: bool = False,
    ):
        self.transform = get_transform(normalisation)
        self.config = EvalConfig(
            cer=cer,
            semantic_distance=semantic_distance,
            entity_list=entity_list or [],
            simple_entity_accuracy=simple_entity_accuracy,
            use_chardiff=use_chardiff,
            oov_set=oov_set or set(),
            keywords=keywords or set(),
            utt_group_map=utt_group_map or {},
            num_top_errors=num_top_errors,
            freq_sort=freq_sort,
            skip_detailed=skip_detailed,
            nocolor=nocolor,
            debug=debug,
        )

    def evaluate(
        self,
        refs: List[str],
        hyps: List[str],
        utt_ids: Optional[List[str]] = None,
    ) -> EvaluationResult:
        """Evaluate hypothesis strings against reference strings.

        Args:
            refs: Reference transcripts, one string per utterance.
            hyps: Hypothesis transcripts, one string per utterance.
            utt_ids: Optional utterance IDs. Defaults to "0", "1", ...

        Returns:
            EvaluationResult with all computed metrics.
        """
        from evalasr.process import _compute
        ref_utts = _strings_to_utts(refs, self.transform, is_reference=True, utt_ids=utt_ids)
        hyp_utts = _strings_to_utts(hyps, self.transform, is_reference=False, utt_ids=utt_ids)
        return _compute(ref_utts, hyp_utts, self.config)

    def evaluate_files(
        self,
        ref_path: str,
        hyp_path: str,
        *,
        isark: bool = False,
        isctm: bool = False,
    ) -> EvaluationResult:
        """Evaluate from text files. Supports plain text, ark, and CTM formats.

        Args:
            ref_path: Path to reference file.
            hyp_path: Path to hypothesis file.
            isark: True if files have utterance IDs as the first token on each line.
            isctm: True if files are in CTM format (utt ... word time duration).

        Returns:
            EvaluationResult with all computed metrics.
        """
        from evalasr.io import read_ref_file, read_hyp_file, read_ctm_file
        from evalasr.process import _compute

        config = dataclasses.replace(self.config, isctm=isctm)
        if isctm:
            ref_utts = read_ctm_file(ref_path, hypothesis_transform=self.transform)
            hyp_utts = read_ctm_file(hyp_path, hypothesis_transform=self.transform)
        else:
            ref_utts = read_ref_file(ref_path, isark, reference_transform=self.transform)
            hyp_utts = read_hyp_file(hyp_path, isark, config.oracle_wer, hypothesis_transform=self.transform)
        return _compute(ref_utts, hyp_utts, config)

    def evaluate_multiple(
        self,
        refs: List[str],
        hyp_entries: List[Tuple[str, List[str]]],
        utt_ids: Optional[List[str]] = None,
    ) -> List[EvaluationResult]:
        """Evaluate multiple hypothesis sets against the same reference.

        Args:
            refs: Reference transcripts.
            hyp_entries: List of (label, hyps) tuples.
            utt_ids: Optional utterance IDs.

        Returns:
            List of EvaluationResult, one per hypothesis entry, each with .label set.
        """
        from evalasr.process import _compute
        ref_utts = _strings_to_utts(refs, self.transform, is_reference=True, utt_ids=utt_ids)
        results = []
        for label, hyps in hyp_entries:
            hyp_utts = _strings_to_utts(hyps, self.transform, is_reference=False, utt_ids=utt_ids)
            result = _compute(ref_utts, hyp_utts, self.config)
            result.label = label
            results.append(result)
        return results

    def evaluate_files_multiple(
        self,
        ref_path: str,
        hyp_paths: List[str],
        *,
        isark: bool = False,
        isctm: bool = False,
    ) -> List[EvaluationResult]:
        """Evaluate multiple hypothesis files against the same reference file.

        Args:
            ref_path: Path to reference file.
            hyp_paths: Paths to hypothesis files. Each file's path is used as its label.
            isark: True if files have utterance IDs as the first token.
            isctm: True if files are in CTM format.

        Returns:
            List of EvaluationResult, one per hypothesis file, each with .label set to its path.
        """
        from evalasr.io import read_ref_file, read_hyp_file, read_ctm_file
        from evalasr.process import _compute

        config = dataclasses.replace(self.config, isctm=isctm)
        if isctm:
            ref_utts = read_ctm_file(ref_path, hypothesis_transform=self.transform)
        else:
            ref_utts = read_ref_file(ref_path, isark, reference_transform=self.transform)

        results = []
        for hyp_path in hyp_paths:
            if isctm:
                hyp_utts = read_ctm_file(hyp_path, hypothesis_transform=self.transform)
            else:
                hyp_utts = read_hyp_file(hyp_path, isark, False, hypothesis_transform=self.transform)
            result = _compute(ref_utts, hyp_utts, config)
            result.label = hyp_path
            results.append(result)
        return results
