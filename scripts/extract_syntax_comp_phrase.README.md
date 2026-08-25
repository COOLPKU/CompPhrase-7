# Syntax-Side CompPhrase-7 Extraction/Mapping

This script extracts and maps syntax-side CompPhrase-7 candidates from a
licensed CTB 8.0 installation using the documented two-stage pipeline aligned
with the paper text.

## Procedure

1. **Reviewed-rule stage.** `extract_syntax_comp_phrase.py` parses CTB
   bracketed files and extracts candidate constituents using the seven
   GPT-5-drafted rules that two linguists jointly reviewed and reconciled.
2. **LLM adjudication stage.** Optionally, the script writes internal LLM tasks
   or calls an OpenAI-compatible chat-completions endpoint. The LLM applies the
   rulebook and local CTB context to accept, reject, or relabel rule-derived
   candidates. This is a quality-control pass, not an independent annotation
   source.

## Public-Release Boundary

Do not release CTB raw text, parse trees, extracted CTB phrase strings, or
`*.internal.*` outputs unless the recipient is licensed for CTB and the release
terms allow it.

Safe public artifacts:

- `rulebook.json`
- `summary.json`
- `syntax_candidates.ctb_safe_metadata.json`
- this script and README

Internal-only artifacts:

- `syntax_candidates.internal.json`
- `syntax_probe_data.internal.json`
- `llm_tasks.internal.jsonl`
- `llm_decisions.internal.jsonl`
- generated `sentence/*.json` files containing CTB phrase strings

## Example Commands

Preview extraction on a few CTB files:

```powershell
python probing\paper\scripts\extract_syntax_comp_phrase.py `
  --limit-files 3 `
  --out-dir probing\paper\syntax_extraction_preview `
  --write-safe `
  --write-internal `
  --write-splits `
  --balanced
```

Generate CTB-safe public metadata from a licensed local CTB copy:

```powershell
python probing\paper\scripts\extract_syntax_comp_phrase.py `
  --ctb-dir probing\raw_data\LDC2013T21\ctb8.0\data\bracketed `
  --out-dir probing\paper\syntax_extraction_public `
  --write-safe
```

Generate internal LLM adjudication tasks:

```powershell
python probing\paper\scripts\extract_syntax_comp_phrase.py `
  --out-dir probing\paper\syntax_extraction_internal `
  --write-internal `
  --write-llm-tasks
```

Run LLM adjudication with an OpenAI-compatible endpoint:

```powershell
$env:OPENAI_API_KEY="..."
python probing\paper\scripts\extract_syntax_comp_phrase.py `
  --out-dir probing\paper\syntax_extraction_internal `
  --run-llm `
  --llm-model gpt-4o-mini `
  --llm-limit 100
```
