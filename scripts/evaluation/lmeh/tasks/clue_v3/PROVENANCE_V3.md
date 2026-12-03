# CLUE public Dev v3: CMNLI completion budget

Protocol: `cc-llm-clue9-public-dev-v3`, profile `full-v3`, output `clue_v3`.
Inherit the nine full-v2 definitions, changing only CMNLI's generation cap from
128 to 512 tokens. Other generation tasks keep 128; CHID remains grouped letter
loglikelihood with the same greedy decoder. Native/training templates, original
CLUE validation snapshot, prompts, gold mappings, stops, greedy/seed42 and all
extractors/scorers remain those described in the included `PROVENANCE_FULL.md`.

Evidence: school `experiment/p0_05_cmnli_budget/runs/v0`, independently audited in
`analysis/v0/report.md`. On the same eight official Qwen3-1.7B prompts, 128 tokens
truncated 8/8, whereas 512 allowed 8/8 natural EOS at 185..401 tokens. All eight
raw 128-token prefixes/non-budget configs matched; 128 texts reproduced v3 smoke.
The change addresses completion coverage, not a dev-score template search or an
official CLUE requirement to use 512. Eight examples do not establish the best
budget or complete full-data generation coverage.

The source first-uppercase extractor is unchanged: an earlier capital S in
Satyajit Ray still makes that response invalid, even if it later gives C. This
known limitation is tracked separately; no post-hoc fallback is added.

full-v2/core-v2/legacy remain available for historical reproduction. New task
names, protocol metadata and output directories prevent silently relabeling old
128-token scores as v3. No aggregate official CLUE score is reported. No model
is trained or changed by selecting this profile.
