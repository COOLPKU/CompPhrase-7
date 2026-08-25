# CompPhrase-7 Dataset

This repository documents and releases the CompPhrase-7 data that can be shared
without redistributing Penn Chinese Treebank (CTB) derived records. It
accompanies our EMNLP 2026 paper (see [Citation](#citation)).

## Contents

- `data/word/full/`: exact COOL-derived word-side train/validation/test splits.
- `data/word/balanced/`: exact balanced word-side splits used in the paper.
- `data/syntax/rulebook.json`: the seven CTB-to-CompPhrase mapping rules.
- `scripts/`: data balancing, CTB candidate extraction, and statistics code.
  The exact historical experiment pipeline is outside this data release.
- `DATA_STATEMENT.md`: provenance, ethics, and intended use.

## Syntax-Side Materials

The syntax-side release is limited to the mapping rulebook, documentation, and
extraction code. No constructed CTB record is included. Licensed CTB users may
run the extraction code on their own CTB 8.0 copy.

## Licenses

**Word-side data.** The COOL-derived word-side files are redistributed with
explicit permission from the resource owners. The permission does not use a
standard SPDX license identifier; copyright in the source annotations remains
with the original resource owners, and users should cite Zheng et al. (2021).
The permission correspondence is on file with the authors and available on
request.

**Syntax-side data.** Penn Chinese Treebank 8.0 is distributed by the Linguistic
Data Consortium as LDC2013T21 and is not redistributed here: this repository
contains no CTB text, trees, sentences, extracted phrase strings, or
record-level coordinates. Users must obtain CTB 8.0 from LDC before running the
extraction script. The authors release their original mapping rules and
documentation under CC BY 4.0, which does not grant rights to CTB itself or
supersede the LDC agreement.

**Code.** The scripts are released under the MIT License; see `LICENSE_CODE`.

## Reproducing the Balanced Splits

The exact released word-side balanced splits can be regenerated with:

```bash
python scripts/make_balanced_splits.py \
  --input-dir data/word/full \
  --output-dir regenerated_word_balanced \
  --paper-word-splits
```

## Citation

If you use CompPhrase-7, please cite:

> Qiliang Liang, Zhong Liang, Hansi Wang, and Yang Liu. 2026. Do Compounds and
> Phrases Follow the Same Combinatorial Principles? What a Multi-Dimensional
> Probing Reveals for Chinese. In Proceedings of the 2026 Conference on
> Empirical Methods in Natural Language Processing (EMNLP 2026).

```bibtex
@inproceedings{liang2026compphrase,
  title     = {Do Compounds and Phrases Follow the Same Combinatorial Principles? What a Multi-Dimensional Probing Reveals for Chinese},
  author    = {Liang, Qiliang and Liang, Zhong and Wang, Hansi and Liu, Yang},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP 2026)},
  year      = {2026}
}
```
