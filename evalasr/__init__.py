from .evaluator import Evaluator
from .models import EvalConfig, EvaluationResult, NormalisationType, OutputFormat, OutputHandles
from .io import read_ref_file, read_hyp_file, read_ctm_file, read_files
from .process import process_lines, process_multiple_outputs, process_output

from .normalisations import (
    cer_contiguous,
    cer_default,
    wer_contiguous,
    wer_default,
    wer_standardize,
    wer_standardize_contiguous,
)
from .text_transforms import (
    AbstractTransform,
    Compose,
    ExpandCommonEnglishContractions,
    ReduceToListOfListOfChars,
    ReduceToListOfListOfWords,
    ReduceToSingleSentence,
    RemoveEmptyStrings,
    RemoveKaldiNonWords,
    RemoveMultipleSpaces,
    RemovePunctuation,
    RemoveSpecificWords,
    RemoveWhiteSpace,
    Strip,
    SubstituteRegexes,
    SubstituteWords,
    ToLowerCase,
    ToUpperCase,
)

name = "evalasr"

__version__ = "1.0.0"
__all__ = [
    # New public API
    "Evaluator",
    "EvaluationResult",
    # Config / models
    "EvalConfig",
    "NormalisationType",
    "OutputFormat",
    "OutputHandles",
    # File I/O
    "read_ref_file",
    "read_hyp_file",
    "read_ctm_file",
    "read_files",
    # Lower-level processing (kept for backwards compatibility)
    "process_lines",
    "process_multiple_outputs",
    "process_output",
    # Text transforms
    "AbstractTransform",
    "Compose",
    "ExpandCommonEnglishContractions",
    "ReduceToListOfListOfChars",
    "ReduceToListOfListOfWords",
    "ReduceToSingleSentence",
    "RemoveEmptyStrings",
    "RemoveKaldiNonWords",
    "RemoveMultipleSpaces",
    "RemovePunctuation",
    "RemoveSpecificWords",
    "RemoveWhiteSpace",
    "Strip",
    "SubstituteRegexes",
    "SubstituteWords",
    "ToLowerCase",
    "ToUpperCase",
    # Normalisation presets
    "cer_contiguous",
    "cer_default",
    "wer_contiguous",
    "wer_default",
    "wer_standardize",
    "wer_standardize_contiguous",
]
