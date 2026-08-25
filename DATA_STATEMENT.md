# Data Statement

## Resource

CompPhrase-7 aligns seven Chinese construction relations at the compound and
phrase scales: subject-predicate, preposition-object, modifier-head,
adverbial-head, serial-verb, verb-object, and verb-complement.

## Sources

The word side is derived from the expert-annotated COOL resource described by
Zheng et al. (2021). The syntax side is derived from Penn Chinese Treebank 8.0
(LDC2013T21). No newly collected human-subject data is included.

## Construction and Review

Word-side records whose annotated senses permit multiple word-formation
structures were excluded. On the syntax side, GPT-5 drafted seven mapping rules
from CTB configurations and function tags. Two linguists jointly reviewed all
seven rule categories and resolved differences through discussion. The agreed
rules were then applied to CTB; an LLM was used only to adjudicate ambiguous
rule-derived cases in context, not as an independent annotation source.

The full data contain 107,963 word records and 193,270 syntax records. The
balanced experimental subsets contain 3,318 word records and 13,356 syntax
records, with equal class counts within each split.

## Ambiguity and Intended Use

CompPhrase-7 supports controlled comparison of relation-type representations
across compound and phrase scales. Isolated strings can remain polysemous, and
the model input does not include sense-disambiguating context. The filtering
and review procedures mitigate but do not eliminate this limitation.

## Ethics and Privacy

The dataset is derived from existing lexical and treebank resources and does
not add human-subject annotations. The relevant release issue is source
provenance and licensing, not human-subject review. CTB text is excluded from
this artifact, as are CTB-derived record-level outputs.
