# CLUE core-v2 (staged four-task profile)

This profile implements TNEWS, CMNLI, CSL and CMRC2018 only. It does not claim
complete CLUE9 acceptance, FewCLUE equivalence or the official leaderboard score.

Prompt and letter extractor reference:
`open-compass/opencompass@4f3812d4a1fb7ab80ab1f91e04494881400a165b`:

- `FewCLUE_tnews_gen_b90e4a.py` and `TNewsDatasetV2`: explicit Chinese options A..O.
- `CLUE_cmnli_gen_1abf97.py` and `CMNLIDatasetV2`: entailment A, contradiction B, neutral C.
- `FewCLUE_csl_gen_28b223.py` and `CslDatasetV2`: keyword suitability, A=no/B=yes.
- `CLUE_CMRC_gen_1bd3c8.py` / `cmrc_postprocess`: requested `答案是` extraction.
- `first_capital_postprocess`: first uppercase character, with invalid answers
  counted wrong and separately reported, without fuzzy/default-label fallback.

Upstream task configs are under
<https://github.com/open-compass/opencompass/tree/4f3812d4a1fb7ab80ab1f91e04494881400a165b/opencompass/configs/datasets>.
Only prompt/mapping behavior is ported; the original full CLUE validation data
is retained at `clue/clue@28178267a609dd08bdc703dd6c931dfc2c2f4431`.

CMRC v5-special scoring reference:
<https://github.com/CLUEbenchmark/CLUE/blob/9e61ddd3659ddb57ed82b4d0ba0a8613dfb55a2e/baselines/models_pytorch/mrc_pytorch/preprocess/cmrc2018_evaluate.py>.
The original scorer is also published by
<https://github.com/ymcui/cmrc2018/blob/c0eb1b6ba219847457e6af3180da722bbeb656af/squad-style-data/cmrc2018_evaluate.py>.
`cmrc.py` preserves its punctuation, NLTK mixed segmentation and longest-common
contiguous substring semantics; it uses a linear-space recurrence instead of
the full DP matrix. Per-question scores are in Harness's 0..1 scale; all gold
answers are retained and maximized as in the source. Missing NLTK data fails
before model loading; no approximate tokenizer fallback is used.

Zero-shot, greedy/seed42, Cache On and a 128-token generation cap are declared
project run choices, not claims about mandatory official benchmark settings.
The remaining five tasks stay in the separately named legacy reproduction
profile until their later implementation. Do not combine these four results
with the legacy five into a purported complete v2 score.
