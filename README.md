# EvalASR

`EvalASR` is a fast python package to evaluate automatic speech recognition predictions. The package is built combining the best from two other evaluation libraries: `texterrors` and `jiwer`.

It supports the following measures:

1. word error rate (WER)
2. match error rate (MER)
3. word information lost (WIL) 
4. word information preserved (WIP) 
5. character error rate (CER)
6. semantic distance (SemDist) using `intfloat/multilingual-e5-base` embeddings
7. entities evaluation (WER, accuracy, recall, precision, F1)
8. keywords and out-of-vocabulary (OOV) words evaluation
9. oracle WER
10. per-group metrics such as per-speaker WER

To compute the measures, one needs to count the errors, namely `substitutions`, `insertions`, and `deletions`. To detect the errors, the model hypotheses should be first aligned with the reference transcriptions. The alignment in `evalASR` is taken from texterrors, which uses the Levenstein distance to align words. The alignment is done on the word level, however, in case of mismatch, instead of assigning the default cost of 1.0, `texterrors` goes down to the character level and assigns the error cost based on the character distance between the words (or roughly speaking word similarity) (see more in the [texterrors post](https://ruabraun.github.io/jekyll/update/2020/11/27/On-word-error-rates.html#newtool)). This "double" layer alignment is enabled with the `-chardiff` option on.

## Usage

```bash
evalasr REF_FILE HYP_FILE [OPTIONS]
```

Write results to an output directory (creates `alignments.txt`, `metrics.txt`, `errors.txt`, and optionally `entities.txt`):

```bash
evalasr ref.txt hyp.txt --isark --use-chardiff --entities-f entities.txt -o results/
```

Add semantic distance scoring (requires `pip install speechbrain sentence-transformers`):

```bash
evalasr ref.txt hyp.txt --isark --semdist -o results/
```

Without `-o`, all output goes to stdout. For the full list of options, see [`docs/cli.md`](docs/cli.md).

## Visualisation

Generate plots from an output directory (requires `pip install matplotlib`):

```bash
python -m evalasr.visualise results/
```

Plots are saved to `results/plots/` and include metric bar charts, a SemDist vs WER scatter, an entity recall curve, and a temporal analysis of WER/MER/WIL across utterances. Optional arguments control entity frequency filtering and rolling mean smoothing:

```bash
python -m evalasr.visualise results/ 3 20
#                                        ^  ^
#                          min_entity_freq  window_divisor (n_utts // divisor)
```

See [`docs/cli.md`](docs/cli.md) for the full plot reference.


## Acknowledgments & Attribution

This library incorporates, combines, and modifies core evaluation and text-alignment code from two open-source speech recognition toolkits:

1. **[texterrors](https://github.com/RuABraun/texterrors)** (Copyright © Rudolf A. Braun)
2. **[jiwer](https://github.com/jitsi/jiwer)** (Copyright © Nik Vaessen)

### Open Source Licensing

This repository is distributed under the terms of the **Apache License 2.0**. 

In compliance with the Apache 2.0 License guidelines:
* Original copyright notices and code attributions from `jiwer` and `texterrors` have been preserved intact within the relevant source files.
* A full copy of the Apache 2.0 License text can be found in the accompanying [LICENSE](./LICENSE) file.
