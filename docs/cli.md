# CLI Reference

```
Usage: evalasr [OPTIONS] REF_FILE HYP_FILES...
```

## Arguments

| Argument | Description |
|---|---|
| `REF_FILE` | Reference text file. |
| `HYP_FILES...` | One or more hypothesis files. |

## Options

### Input format

| Option | Description |
|---|---|
| `--isark` | Text files start with utterance ID. |
| `--isctm` | Text files start with utterance ID and end with word, time, duration. |

### Alignment

| Option | Description |
|---|---|
| `--use-chardiff` | Use character Levenshtein distance for better alignment, at the cost of slightly higher reported WER. |

### Metrics

| Option | Description |
|---|---|
| `--cer` | Calculate CER. |
| `--oov-list-f TEXT` | List of OOV words; reports OOV-CER and OOV-WER. |
| `--keywords-f TEXT` | Keyword list file; reports keyword recall, precision, and F1. |
| `--oracle-wer` | Hyp file should have multiple hypotheses per utterance; lowest edit distance is used for WER. |

### Entity evaluation

| Option | Short | Description |
|---|---|---|
| `--entities-f TEXT` | | File with named entities (one per line, single or multi-word) for entity-specific WER. |
| `--entities-eval` | | Auto-extract named entities from reference using spaCy (`en_core_web_sm`) when `--entities-f` is not provided. |
| `--simple-entity-accuracy` | `-w` | Casing-based heuristic entity detection; matches entities ignoring whitespace. |
| `--entity-details TEXT` | | Optional TSV file with one row per entity occurrence and normalised compact model output. |

### Normalisation

| Option | Choices | Default | Description |
|---|---|---|---|
| `--normalisation` | `wer_default`, `wer_standardize` | `wer_default` | Text normalisation applied before scoring. `wer_default`: strip and split. `wer_standardize`: also lowercase, expand contractions, remove non-words. |

### Grouping

| Option | Description |
|---|---|
| `--utt-group-map TEXT` | File mapping utterance IDs to groups; WER is reported per group. |

### Semantic distance

| Option | Description |
|---|---|
| `--semantic-distance` / `--semdist` | Compute SemDist using `intfloat/multilingual-e5-base` sentence embeddings via SpeechBrain's `BaseSemDistStats`. Score is written to `metrics.txt`. Requires `pip install speechbrain sentence-transformers`. The model is downloaded on first use and cached. |

### Output control

| Option | Short | Default | Description |
|---|---|---|---|
| `--out TEXT` | `-o` | | Output directory. Creates `alignments.txt` (per-utterance alignment), `metrics.txt` (aggregate scores), `errors.txt` (insertion/deletion/substitution lists), and `entities.txt` (per-entity WER breakdown, only when `--entities-f` or `--entities-eval` is used). Without `--out`, all output goes to stdout. |
| `--output-format` | | `text` | `text` or `json`. JSON contains only aggregate statistics and top-error summaries. |
| `--skip-detailed` | `-s` | | Suppress per-utterance alignment table; print aggregate metrics only. |
| `--num-top-errors INTEGER` | | `10` | Number of top insertions, deletions, and substitutions to display. |
| `--freq-sort` | | | Sort error lists by relative frequency instead of absolute count. |
| `--usecolor` | `-c` | | Colour-coded alignment output. Pipe through `less -R`. |

### Other

| Option | Short | Description |
|---|---|---|
| `--debug` | `-d` | Print debug messages; writes cost matrix to `summedcost`. |
| `--help` | `-h` | Show help and exit. |

---

## Visualisation

```
python -m evalasr.visualise <output_dir> [min_entity_freq] [window_divisor]
```

Reads `evaluation_summary.csv`, `evaluation_per_utt.csv`, and `entities.txt` from `<output_dir>` and writes PNG plots to `<output_dir>/plots/`.

| Argument | Default | Description |
|---|---|---|
| `output_dir` | — | Path to an `--out` output directory. |
| `min_entity_freq` | `3` | Minimum entity occurrence count for inclusion in the recall curve. |
| `window_divisor` | `20` | Rolling mean window for the temporal plot = `n_utts // window_divisor`. Higher = less smoothing. |

### Output plots

| File | Description |
|---|---|
| `metrics_comparison.png` | Bar chart: WER, MER, WIL. |
| `entity_wer_vs_wer.png` | Bar chart: WER, Entity WER, Non-Entity WER. Skipped if no entity data. |
| `entity_scores.png` | Bar chart: Entity Recall, Precision, F1. Skipped if no entity data. |
| `semdist_vs_wer.png` | Scatter: per-utterance WER (x) vs SemDist (y) with trend line. Skipped if `--semdist` was not used. |
| `entity_recall_curve.png` | Cumulative entity recall curve + per-entity scatter coloured by frequency. Skipped if `entities.txt` absent. |
| `metrics_per_utt.png` | Temporal analysis: WER, MER, WIL rolling mean lines across utterances. |

Plots skip silently if the required data columns are missing. Requires `pip install matplotlib`.
