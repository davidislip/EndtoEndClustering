# Predicting vowel frames for unseen speakers

This experiment asks whether pooling similar acoustic measurements helps predict
other frames of the same utterance in a new speaker. It repurposes a speech
classification benchmark. Classification accuracies from the original study
do not measure this task.

## Pair construction

The [source file layout](https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/connectionist-bench/vowel/vowel-context.names)
identifies 15 speakers. Each contributes 11 vowels with six observations per
vowel. The 990 rows are ordered by speaker, frame and vowel. Each task contains
one speaker's 33 input rows and 33 target rows. Within each vowel, pair
observations 1 → 4, 2 → 5 and 3 → 6 in file order. Apply the same permutation
to inputs, targets and class labels with NumPy's `default_rng(speaker_id)`.
The model receives only the ten unscaled log area ratios in columns 3–12
(zero-based). Speaker ID, sex, split indicator and vowel class are excluded.
Vowel labels let us assess cluster recovery separately from prediction.

| Split | Speaker IDs | Paired rows |
| --- | --- | ---: |
| Training | 0, 1, 2, 4, 5, 6 | 198 |
| Validation | 3, 7 | 66 |
| Test | 8–14 | 231 |

We retain UCI's test speakers and reserve one speaker from each recorded sex
group in the original training set for validation. Compare methods on the
same seven test speakers. Frames within a speaker are dependent, so the unit
for uncertainty is the speaker. Seven test speakers give limited precision.

## What the target measures

UCI's summary refers to six repetitions. The [original thesis excerpt in
`vowel.names`](https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/connectionist-bench/vowel/vowel.names)
describes one utterance per word per speaker, sampled in six windows. We adopt
the latter interpretation. Within the training speakers, the mean squared
difference per feature between observations of the same vowel is 0.0221 for
adjacent positions and 0.0835 at our chosen lag of three, averaging over all
valid pairs at each lag. This sensitivity to position makes the copy-input
baseline particularly important. Noise may be correlated or biased. A lower
target error supports frame prediction alone and cannot establish recovery of
an unobserved clean signal.

## Source and reproducibility

D. Deterding, M. Niranjan and T. Robinson (1988),
[Connectionist Bench (Vowel Recognition – Deterding Data)](https://doi.org/10.24432/C58P4S),
UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Peter Turney supplied the context-annotated format. The pairing, validation
split and row permutation are adaptations for this study.

`load_vowel(Path("runs/data"))` downloads the [original data file](https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/connectionist-bench/vowel/vowel-context.data)
once and verifies its SHA-256 on every load. For offline use, place the
unchanged `vowel-context.data` from the [UCI archive](https://archive.ics.uci.edu/static/public/152/connectionist+bench+vowel+recognition+deterding+data.zip)
in the cache directory. If verification fails, compare against the archive
and check for line-ending conversions before replacing the cached file.

```text
1e5c40bdd0b6705c75586eb23f5d9c3078e9588f48bc5c2c98da219fe83fff29
```
