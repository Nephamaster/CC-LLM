# CLUE public Dev v2: complete nine-task implementation

Protocol ID: `cc-llm-clue9-public-dev-v2`. Full original CLUE public validation,
including historical CMNLI, at `clue/clue@28178267a609dd08bdc703dd6c931dfc2c2f4431`.
This is a per-task evaluation protocol, not the current official leaderboard
aggregate and not a claim of a unique official LLM prompt.

Four tasks include the unchanged core task definitions; see `PROVENANCE.md` in
the copied bundle for TNEWS, CMNLI, CSL and official CMRC scoring references.
All nine read validation files only; zero-shot does not download training/test
splits. HF/batch1, greedy/seed42, Cache On and 128 generated tokens remain the
project's declared run choices. CHID uses conditional likelihood, not generation.

`protocol.clue_validation_dataset` reads each task's single validation Parquet
shard from this exact commit, preserving its embedded ClassLabel features.
It uses the generic Parquet builder so datasets 4.8.4 does not attach the repo's
three-split metadata to a validation-only selection. Cached immutable files are
reused before Hub requests. Standard builder verification and the project's
row-count/semantic-label/CHID/C3 checks remain enabled; train/test are not fetched.
The manifest also records the loader source hash.

Additional selected sources at
[`open-compass/opencompass@4f3812d4a1fb7ab80ab1f91e04494881400a165b`](https://github.com/open-compass/opencompass/tree/4f3812d4a1fb7ab80ab1f91e04494881400a165b/opencompass/configs/datasets):

- AFQMC: `CLUE_afqmc_gen_901306.py`, A=not fully equivalent/B=fully equivalent.
- WSC: `FewCLUE_cluewsc_gen_c68933.py` and `CluewscDatasetV2`; true=A/false=B.
  Retain original text and target spans/indices; do not substitute mentions or
  switch to FewCLUE data.
- C3: `CLUE_C3_gen_8c358f.py` and `C3Dataset_V2`; join original context strings
  without an inserted delimiter. Four choices reproduce the selected prompt.
  Original 2/3-choice questions use dynamic lists in the same format, without
  invented options. Extract the first uppercase character as in the source;
  reject letters outside that document's actual choices.
- CHID: option-list pattern from `FewCLUE_chid_gen_0a29a2.py`, explicitly adapted
  to original full CLUE ten-candidate groups. Keep the target's source paragraph,
  replacing just its tag with `______`, and leave other blank tags intact.
  Score displayed letters A..J by unnormalized HF conditional loglikelihood;
  retain all scores, group IDs, blank IDs, source paragraphs and shared candidates.

CHID assignment follows
[`CLUEbenchmark/CLUE@9e61ddd` `logits_matrix_to_array`](https://github.com/CLUEbenchmark/CLUE/blob/9e61ddd3659ddb57ed82b4d0ba0a8613dfb55a2e/baselines/models_pytorch/mrc_pytorch/preprocess/CHID_preprocess.py),
the `get_final_predictions(g=True)` baseline decoder. Its stable sort enumerates
candidate first, blank second; equal-score order is preserved. This is greedy
without candidate reuse, not Hungarian optimization or independent argmax.
Accuracy is total correct blanks / total blanks. Each Harness document remains
a whole group, including under LIMIT, and its metric payload retains numerator
and denominator for weighted aggregation. The letter-LL bridge is a documented
LLM adapter, not a CLUE requirement to use loglikelihood.

IFLYTEK is an explicit adapter using the answer-choice-list pattern documented
by [`pCLUE@302aefc`](https://github.com/CLUEbenchmark/pCLUE/tree/302aefc8abe78ec1cce7324670c2d949150fcdc8),
with the original CLUE 119 unique label names in numeric-ID order, not pCLUE's
shortened aliases/data. The frozen `iflytek_labels.jsonl` is the original official
labels dictionary audited in P0-04. Extraction strips outer whitespace only;
the entire output must exactly match an official name. No synonyms, substring
matching, punctuation cleanup or fallback class is introduced.

AFQMC/WSC/C3 use the selected source's first-uppercase extractor, even when a
sentence's initial uppercase character makes a response invalid. Classification
invalids count as errors; full-label-space Macro-F1 and confusion matrices are
diagnostics only. No diagnostic replaces the selected official task metric.
