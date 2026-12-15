# FinBERT vs. General-Purpose Sentiment Models on Financial Text

Does a finance-specialised sentiment model keep its edge when the text changes? This project scores `ProsusAI/finbert` against two general-purpose models on Financial PhraseBank and on a held-aside set of financial tweets. It runs end to end in one Kaggle notebook. Nothing is trained: every model is scored as published.

## Overview

Sentiment in financial text is not sentiment in everyday language. "Operating profit decreased to EUR 11.2 mn from EUR 16.6 mn" contains no negative word, yet any investor reads it as bad news. The question is how much domain-specific fine-tuning matters, and how much of a specialist's reported edge survives on text it was not tuned on.

**Models compared**

| Model | Trained on | Labels |
|---|---|---|
| `ProsusAI/finbert` | Financial text; fine-tuned on Financial PhraseBank | negative / neutral / positive |
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | Tweets | negative / neutral / positive |
| `distilbert-base-uncased-finetuned-sst-2-english` | Movie reviews (SST-2) | negative / positive only |

**Evaluation data**

| Dataset | Sentences | Description |
|---|---|---|
| Financial PhraseBank, `allagree` | 2,258 | News sentences where every annotator agreed on the label |
| Financial PhraseBank, `50agree` | 4,846 | Sentences with at least 50% annotator agreement, so it includes contested cases |
| Twitter financial news, validation split | 2,388 | Finance tweets labelled bearish / bullish / neutral |

**Method.** Each sentence is scored once per model. The model's top label is normalised to negative / neutral / positive (bearish → negative, bullish → positive). We report accuracy, macro-F1, per-class precision and recall, and confusion matrices, always against a naive benchmark that predicts the majority class (neutral) for every sentence. A paired analysis then compares FinBERT and Twitter-RoBERTa sentence by sentence.

**Which data is in-sample.** FinBERT was fine-tuned on Financial PhraseBank, so PhraseBank is likely in-sample for it. The financial tweets are not part of its documented training data, which makes them the out-of-sample check. I could not verify that there is zero overlap.

## Results

### Headline numbers

| Dataset | Naive benchmark (always neutral) | FinBERT | Twitter-RoBERTa | DistilBERT-SST2 |
|---|---|---|---|---|
| PhraseBank `allagree` (n = 2,258) | 61.3% | **97.2%** (macro-F1 0.962) | 71.4% (0.575) | 25.9% (0.249) |
| PhraseBank `50agree` (n = 4,846) | 59.4% | **89.0%** (0.883) | 67.5% (0.575) | 29.9% (0.281) |
| Financial tweets (n = 2,388) | 65.6% | **72.5%** (0.668) | 70.3% (0.613) | 21.9% (0.222) |

Excess accuracy over the naive benchmark, in percentage points:

| Dataset | FinBERT | Twitter-RoBERTa | DistilBERT-SST2 |
|---|---|---|---|
| PhraseBank `allagree` | +35.8 | +10.1 | −35.4 |
| PhraseBank `50agree` | +29.6 | +8.1 | −29.5 |
| Financial tweets | +7.0 | +4.7 | −43.7 |

### Findings
**1. In-sample, FinBERT dominates, but discount the print.**
FinBERT posts +35.8 pts (`allagree`) and +29.6 pts (`50agree`) of excess accuracy over benchmark, with macro-F1 of 0.96 and 0.88. It was fine-tuned on this dataset, so these figures are effectively a backtest on the training window: flattering by construction, with data leakage built in.
**In plain terms:** imagine a student who studied from the exam paper itself. A top mark shows they learned the material, but not how they would do on a fresh paper. Read the score as a ceiling, not a forecast.

**2. Out-of-sample, the edge compresses to roughly 220 bps and is statistically borderline.**
On financial tweets FinBERT leads by 2.2 pts in accuracy (72.5% vs 70.3%) and 0.055 in macro-F1. Excess over benchmark is only +7.0 pts against +4.7 pts, so neither model adds much alpha over a trivial "always neutral" call. An exact McNemar test on the paired predictions gives p ≈ 0.057, not significant at the 5% level. Training exposure and text style are confounded here, so this is not a clean ablation.
**In plain terms:** on text it had not studied, the specialist is only slightly ahead of the generalist. If the two were truly equal, a gap this large would show up by chance roughly 1 time in 17, so it could plausibly be luck. And because tweets differ from news in style as well as subject, we cannot say which of the two is behind the gap.

**3. Twitter-RoBERTa under-calls direction.**
Directional recall is poor: negative 34% and positive 28% on `allagree` (37% and 34% on `50agree`), against 97.5% on neutral. Precision on those calls is high (0.87–0.89 on `allagree`), so it is right when it takes a view but misses most of the book. In finance the signal lives in figures and direction words ("decreased", "swung to a net profit", "cuts to Sell", "price target cut"), not emotive vocabulary, and the model reads these as flat.
**In plain terms:** it was trained to pick up feelings, such as "love", "hate" and "awful". Financial news rarely uses them. "Profit fell from EUR 16.6 mn to EUR 11.2 mn" is bad news, but nobody sounds upset. Think of a smoke alarm that is usually right when it goes off, but sleeps through most fires.

**4. FinBERT over-reads routine announcements.**
Its error profile is the mirror image: 76% of its `50agree` errors (409 of 535) and 58% of its tweet errors (382 of 656) are neutral items called directional, false positives on noise (share-subscription notices, a marketing trial, "A 2001 agreement expired earlier this month"). On tweets its negative precision is only 0.49, with 213 neutral tweets flagged negative. It also misses figurative language ("Analysts Eviscerate Musk's Cybertruck") and read at least one clearly positive headline ("Revises Outlooks to Positive") as neutral.
**In plain terms:** FinBERT has learned that financial text is full of meaningful signals, and it sometimes sees them where there are none, like an analyst who flags every routine filing as a red flag. It also struggles with slang and colourful phrasing, which were not part of its training diet.

**5. The two models make different mistakes, and the lead depends on the dataset.**

| Dataset | FinBERT right, RoBERTa wrong | RoBERTa right, FinBERT wrong | Both wrong |
|---|---|---|---|
| PhraseBank `allagree` | 625 | 44 | 20 |
| PhraseBank `50agree` | 1,371 | 332 | 203 |
| Financial tweets | 401 | 348 | 308 |

In-sample the ledger is lopsided (about 14:1 on `allagree`, 4:1 on `50agree`); out-of-sample it is nearly balanced (about 1.15:1, a net of 53 of 2,388 sentences). On tweets 308 sentences (13%) are wrong for both models, which points to label noise or genuinely ambiguous text. The low error overlap suggests an ensemble or cross-check could add value, though that is untested here.
**In plain terms:** the table scores who wins each sentence-by-sentence argument. On PhraseBank FinBERT wins almost every dispute. On tweets the two split the wins roughly evenly, so each catches things the other misses, and about one tweet in eight stumps both.

**6. Ambiguity hurts both models.**
On the roughly 2,590 contested sentences (`50agree` minus `allagree`, approximate because the `allagree` mirror has six fewer rows than the original), FinBERT scores about 82% against 97% on unanimous sentences, and Twitter-RoBERTa about 64% against 71%. FinBERT's contested-subset figure is likely still in-sample.
**In plain terms:** these are the sentences where the human labellers themselves disagreed. When people split, models struggle too, so part of the shortfall probably reflects ambiguity in the text and not just a weak model.

**7. DistilBERT-SST2 is a structural mismatch, not a contender.**
Its binary head cannot output neutral, the dominant class at 59–66% of each dataset, so it sits 29–44 pts below the naive benchmark by construction. It serves as a floor only.
**In plain terms:** a yes/no model asked a three-way question will always get the middle answer wrong. It is here to show what a mismatched tool looks like, not as a serious competitor.

### Bottom line

FinBERT is the better instrument for financial text, but most of its PhraseBank lead is likely in-sample. Out-of-sample on tweets the edge is about 2 pts and not conclusive at the 5% level. The two failure modes differ: the tweet model misses directional calls, while FinBERT raises false signals on neutral text.

### Caveats

- One run per model and dataset. Inference is deterministic, so there is no seed variance, but there is no confidence interval on the accuracy figures either; only the FinBERT vs. Twitter-RoBERTa tweet gap has a paired test.
- Domain knowledge and text style are confounded in the PhraseBank-to-tweets comparison.
- The example sentences quoted above are the first hits in dataset order, not a random sample. Treat the patterns they show as leads, not findings.
- PhraseBank is loaded from community mirrors (see below), not the original release.

## Usage

The notebook was developed and run on Kaggle.

1. In Kaggle, create a new notebook and choose **File → Import Notebook**, then upload `finbert_vs_general_models.ipynb`.
2. Open **Session options** and set **Internet → On** (needed to download models and datasets from Hugging Face). Set **Accelerator → GPU** for speed; this is optional.
3. In the settings cell, set `EXTRA_EVAL = True` to include the financial tweets set, which the out-of-sample results above depend on.
4. Run all cells.

Use `LIMIT = 500` first for a quick smoke test. To run outside Kaggle, install `torch transformers datasets scikit-learn pandas matplotlib`; this has not been tested.

### Configuration

All settings live in one cell near the top of the notebook.

| Setting | Default | Meaning |
|---|---|---|
| `CONFIGS` | `["allagree", "50agree"]` | PhraseBank subsets to evaluate |
| `EXTRA_EVAL` | `False` | Also evaluate on the financial tweets set |
| `LIMIT` | `None` | Randomly subsample each dataset to N sentences (seed 0) |
| `BATCH_SIZE` | `32` | Inference batch size |
| `MAX_LENGTH` | `128` | Token limit; longer inputs are truncated |
| `SHOW_ERRORS` | `8` | Example disagreements printed per direction |
| `MODELS` | three models above | Display name → Hugging Face model id |

### Outputs

- A summary table with accuracy and macro-F1 for each model and dataset, plus the naive benchmark.
- Confusion-matrix plots, one row per dataset.
- A per-class precision / recall / F1 report for every model and dataset.
- Disagreement examples in both directions between the first two models in `MODELS`.
- `predictions_<dataset>.csv` per dataset, with columns `text`, `gold`, and one prediction column per model. These are saved to `/kaggle/working`, or the current directory outside Kaggle.

## Repository contents

```
finbert_vs_general_models.ipynb   # data loading, inference, metrics, plots, error analysis
README.md
```

## Data and model sources

- **Financial PhraseBank** (Malo et al., 2014). The official `takala/financial_phrasebank` repository uses a loading script that current versions of `datasets` refuse to run, so the notebook loads parquet mirrors instead: `atrost/financial_phrasebank` for `50agree` (4,846 sentences) and `vatolinalex/financial_phrasebank` for `allagree` (2,258 sentences; the original has 2,264). The mirrors' train / validation / test splits are merged back into the full set. The labels use PhraseBank's standard ids (0 negative, 1 neutral, 2 positive).
- **Twitter financial news sentiment:** `zeroshot/twitter-financial-news-sentiment`, validation split.
- **Models:** downloaded from the Hugging Face Hub at run time. Revisions are not pinned, so exact reproduction months later requires pinning them.

## Licensing

The Hugging Face dataset card lists Financial PhraseBank as CC BY-NC-SA 3.0, which restricts commercial use. Check the licenses of the mirrors, the tweets dataset and each model before redistributing data or using any of this commercially. Add a license for the notebook itself.

## Next steps

- Add a formal-text financial set that FinBERT was not tuned on, to separate training exposure from text style.
- Replace the first-N error examples with a random sample.
- Add a fine-tuned general model as a stronger baseline than the zero-shot ones.
- Add confidence intervals (bootstrap) to the accuracy and macro-F1 figures.

## References

- Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063.
- Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). Good debt or bad debt: Detecting semantic orientations in economic texts. *Journal of the Association for Information Science and Technology*, 65(4).
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). *DistilBERT, a distilled version of BERT.* arXiv:1910.01108.
