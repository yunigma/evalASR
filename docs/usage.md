# Usage

### Command line

```bash
evalasr REF_FILE HYP_FILE [OPTIONS]
```

By default plain text files, one utterance per line:

```bash
evalasr ref.txt hyp.txt
```

ARK format (utterance ID as first token on each line):

```bash
evalasr ref.txt hyp.txt --isark
```

Write output to a file instead of stdout:

```bash
evalasr ref.txt hyp.txt --isark -o report.txt
```

Compare multiple hypothesis files side by side:

```bash
evalasr ref.txt hyp_a.txt hyp_b.txt --isark -o report.txt
```

### Python API

```python
from evalasr import Evaluator

ev = Evaluator(cer=True, use_chardiff=True)
result = ev.evaluate(refs=["hello world"], hyps=["helo world"])
print(result.wer)

result = ev.evaluate_files("ref.txt", "hyp.txt", isark=True)
result.save("results/")
```

Compare multiple hypothesis sets against the same reference:

```python
ev = Evaluator(cer=True, semantic_distance=True, entity_list=[["google"]])
results = ev.evaluate_multiple(refs, [("model_a", hyps_a), ("model_b", hyps_b)])
results = ev.evaluate_files_multiple("ref.txt", ["hyp_a.txt", "hyp_b.txt"], isark=True)
```

`EvaluationResult` exposes `wer`, `mer`, `ser`, `wip`, `wil`, `cer`, `semdist`, `entity_wer`/`entity_recall`/`entity_precision`/`entity_f1`, and `per_utt`, plus `to_dict()`, `to_dataframe()`, and `save(output_dir)`.

## Input and output formats

### Reference and hypothesis files

Two formats are supported.

**Plain text** (one utterance per line, `--isark` not set):
```
short one here
quite a bit of longer sentence
```

**ARK format** (`--isark`): utterance ID as the first whitespace-separated token, followed by words. IDs must be unique in the reference file.
```
utt_001 short one here
utt_002 quite a bit of longer sentence
```

**CTM format** (`--isctm`): one word per line, fields are `utt_id channel time duration word`. Used when timing information is available and enables time-based alignment.
```
utt_001 A 0.10 0.25 short
utt_001 A 0.40 0.30 one
```

### Auxiliary input files

| File | Option | Format |
|---|---|---|
| OOV list | `--oov-list-f` | One word per line; extra columns ignored |
| Keyword list | `--keywords-f` | One single word per line |
| Utterance–group map | `--utt-group-map` | `utt_id  group_name` per line |
| Named entity list | `--entities-f` | One entity per line, multi-word entities space-separated |

### Output formats

**Text** (default): per-utterance alignment table followed by aggregate metrics and top error lists.

```
"ref.txt" is treated as reference, "hyp.txt" as hypothesis. Errors are capitalized.
Per utt details:
utt_001
SHORT   *   one HERE
SHOE  ORDER      *

WER: 78.9 (ins 5, del 4, sub 6 / 19)
MER: 62.5
SER: 100.0
WIP: 21.3
WIL: 78.7

Insertions:
order   1
...
```

**JSON** (`--output-format json`): aggregate statistics and top-N error lists only, no per-utterance detail. Suitable for downstream processing.

## Analysis options

### Alignment

| Option | Description |
|---|---|
| `--use-chardiff` | Character-level Levenshtein cost for alignment. Produces better-aligned output at the cost of slightly higher reported WER. Recommended when hypotheses contain split or merged words. |
| `--isctm` | Use CTM timing information for alignment instead of edit distance. |

### Metrics

| Option | Description |
|---|---|
| `--cer` | Also report Character Error Rate. |
| `--oov-list-f FILE` | Report OOV-CER and OOV-WER for words in the given list. |
| `--keywords-f FILE` | Report keyword recall, precision, and F1. |
| `--oracle-wer` | Each utterance in the hypothesis file may have multiple alternatives (ARK format, repeated `utt_id`); the one with the lowest edit distance is chosen. Gives a lower-bound WER. |

### Entity evaluation

| Option | Description |
|---|---|
| `--entities-f FILE` | Explicit named entity list. Reports entity WER, non-entity WER, and per-entity recall/precision/F1. Multi-word entities supported. |
| `--entities-eval` | Auto-extract named entities from the reference using spaCy (`en_core_web_sm`). Used when no entity list is available. |
| `--simple-entity-accuracy` | Casing-based heuristic entity detection (no entity list needed). Matches entities ignoring whitespace. |
| `--entity-details FILE` | Write a TSV with one row per entity occurrence (reference, hypothesis output, match/substitution/deletion). |

### Output control

| Option | Description |
|---|---|
| `--skip-detailed` / `-s` | Suppress per-utterance alignment table; print aggregate metrics only. |
| `--num-top-errors N` | Number of top insertions, deletions, and substitutions to display (default: 10). |
| `--freq-sort` | Sort error lists by relative frequency (errors / total occurrences) instead of absolute count. |
| `--usecolor` / `-c` | Colour-coded alignment: green = reference, red = hypothesis error. Pipe through `less -R`. |
| `--output-format` | `text` (default) or `json`. |
| `-o FILE` | Write output to file instead of stdout. |

### Normalisation

| Option | Description |
|---|---|
| `--normalisation wer_default` | Strip and split only (default). |
| `--normalisation wer_standardize` | Also lowercase, expand English contractions, remove non-speech tokens (`[noise]`, `<unk>`, etc.). |

### Grouping

| Option | Description |
|---|---|
| `--utt-group-map FILE` | Map utterances to groups (e.g. speakers, domains). WER is reported per group in addition to the overall score. |