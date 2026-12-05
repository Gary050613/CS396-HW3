# CS396 HW3: How well do open-source AI-text detectors work?

This repo evaluates **six** open-source AI-text detectors from Hugging Face on **1,949 labelled texts** drawn from **two datasets** (three evaluation sets).

- **Code and full results:** [`ai_detector_eval.ipynb`](ai_detector_eval.ipynb), with all outputs rendered. Model wrappers are in [`src/detectors.py`](src/detectors.py).
- **Raw per-text scores:** [`results/scores.csv`](results/scores.csv). Metrics are in [`results/metrics.csv`](results/metrics.csv).

## Setup

**Detectors.** Each one is wrapped to output P(AI) and uses its own label convention, verified against its config or model card:

| Detector | Base model | Notes |
|---|---|---|
| [openai-community/roberta-base-openai-detector](https://huggingface.co/openai-community/roberta-base-openai-detector) | RoBERTa-base | Trained on GPT-2 output (2019). |
| [Hello-SimpleAI/chatgpt-detector-roberta](https://huggingface.co/Hello-SimpleAI/chatgpt-detector-roberta) | RoBERTa-base | Trained on the HC3 dataset (ChatGPT, Jan 2023). |
| [pritamdeb68/BERTAIDetector](https://huggingface.co/pritamdeb68/BERTAIDetector) | BERT-base | Trained on the Kaggle LLM-Detect essays, using 5–100-word snippets. |
| [Abuzaid01/Ai_Human_text_detect](https://huggingface.co/Abuzaid01/Ai_Human_text_detect) | RoBERTa-base | The model card does not name its training data. |
| [desklib/ai-text-detector-v1.01](https://huggingface.co/desklib/ai-text-detector-v1.01) | DeBERTa-v3-large | Top of the RAID leaderboard. Has a custom mean-pooling head. |
| [VoightKampffLabs/voi-slop-detect-380M](https://huggingface.co/VoightKampffLabs/voi-slop-detect-380M) | UltraBERT-380M | Trained on 2025–26 LLMs. Ships its own decision threshold (0.426). |

**Evaluation sets.**

| Set | Human | AI | What it tests |
|---|---|---|---|
| **Defactify, clean** (validation split) | 300 news articles | 300: 50 each from GPT-4o, Gemma-2-9B, Llama-3-8B, Mistral-7B, Qwen-2-72B and Yi-Large | Detection of modern LLMs |
| **Defactify, noisy** (test split) | 300 | 300 (50 per generator) | Robustness. This split has character-level noise in **both** classes: inserted gibberish tokens, dropped words, and spaces before punctuation (` .`). |
| **ChatGPT-Detector-Bias** ([Liang et al., 2023](https://arxiv.org/abs/2304.02819)) | 306 essays: 91 non-native TOEFL, 70 US college, 145 Stanford CS224N | 443: GPT-3, GPT-3 with prompt engineering, and GPT-4-polished TOEFL | Bias against non-native writers, and older generators |

Defactify contained 63 GPT-4o rows that were API error messages rather than generated text. These were removed, along with every text under 50 words.

**Metrics.**
- **AUROC** measures how well a model ranks AI texts above human ones, with no threshold.
- **Accuracy, TPR (share of AI texts caught) and FPR (share of human texts wrongly flagged)** use each model's default threshold: 0.5, or 0.426 for voi-380M.
- **95% confidence intervals** come from 1,000 stratified bootstrap resamples.

RAID was not used as an evaluation set because desklib was trained on it.

## Results

**Pooled over all 1,949 texts:**

| Detector | AUROC [95% CI] | Accuracy [95% CI] | TPR | FPR |
|---|---|---|---|---|
| desklib DeBERTa-v3-L | 0.961 [0.953, 0.967] | **0.802** [0.787, 0.818] | 0.988 | 0.411 |
| VoightKampff voi-380M | 0.936 [0.926, 0.946] | 0.780 [0.764, 0.796] | 0.594 | **0.006** |
| Abuzaid01 RoBERTa | **0.965** [0.957, 0.972] | 0.628 [0.615, 0.640] | **0.996** | 0.796 |
| pritamdeb68 BERTAIDetector | 0.831 [0.812, 0.851] | 0.663 [0.645, 0.682] | 0.849 | 0.550 |
| HelloSimpleAI ChatGPT-RoBERTa | 0.657 [0.633, 0.681] | 0.576 [0.560, 0.593] | 0.260 | 0.060 |
| OpenAI RoBERTa (GPT-2 detector) | 0.518 [0.494, 0.544] | 0.537 [0.521, 0.554] | 0.237 | 0.117 |

**AUROC on each set:**

| Detector | Clean | Noisy | Bias |
|---|---|---|---|
| desklib | **1.000** | **0.995** | 0.955 |
| voi-380M | 0.994 | 0.931 | **0.964** |
| Abuzaid01 | 0.998 | 0.960 | 0.953 |
| pritamdeb68 | 0.982 | 0.697 | 0.958 |
| HelloSimpleAI | 0.756 | 0.641 | 0.711 |
| OpenAI GPT-2 detector | 0.725 | 0.189 | 0.563 |

![AUROC by detector and dataset](figures/auroc_by_dataset.png)
![Flag rate by source](figures/flag_rate_heatmap.png)
![ROC curves](figures/roc_curves.png)

## Which model performs best?

**Overall, desklib/ai-text-detector-v1.01 performs best.** Its pooled accuracy is the highest of the six at 80.2% (95% CI 78.7–81.8%), and its pooled AUROC of 0.961 is statistically tied with the top score (Abuzaid01 at 0.965, overlapping CIs). It is also the only detector that survives character-level noise. Its AUROC barely changes between clean and noisy Defactify (1.000 → 0.995), and it still catches 98% of noisy AI text while flagging only 6% of noisy human text. Under the same noise, voi-380M's recall collapses from 96% to 16%, pritamdeb68's AUROC falls from 0.982 to 0.697, and the OpenAI GPT-2 detector inverts, dropping to an AUROC of 0.189, well below chance.

The best model still has a serious weakness: **calibration**. At its default threshold of 0.5, desklib flags 72% of clean human news articles, 51% of real CS224N reports and 54% of real TOEFL essays as AI, for a pooled false-positive rate of 41%. Abuzaid01 shows the same pattern in a worse form: it ranks texts almost perfectly (clean AUROC 0.998) but flags 80% of all human texts. Calibration is fixable. If each model's threshold is set to give a 5% false-positive rate on clean Defactify, Abuzaid01's clean accuracy rises from 54.5% to 97.0%. On the ChatGPT-Detector-Bias set its accuracy rises from 61.3% to 89.5%, though its false-positive rate there is 22%, so the tuned threshold only partly transfers to a new domain. In practice the ranking signal is strong, and the decision threshold has to be tuned on data from the domain where the detector will be used.

**voi-380M is the best choice when false accusations are costly.** It is the only model that is well calibrated out of the box. Its pooled false-positive rate is 0.6% (2 of 91 TOEFL essays and 0 of 215 native-speaker essays), and its accuracy on clean Defactify is 97.5%. The cost is recall on older and noisy text: it catches only 53–58% of GPT-3 essays and 16% of noisy AI text.

The two older detectors do not work on modern LLM output. HelloSimpleAI catches 0% of GPT-4o and Gemma-2 text, and the OpenAI GPT-2 detector catches 2% of GPT-4o text.

The older detectors also reproduce the bias that Liang et al. reported:

| Detector | FPR on non-native TOEFL essays | FPR on native CS224N reports |
|---|---|---|
| OpenAI GPT-2 detector | 58% | 1% |
| HelloSimpleAI | 36% | 7% |
| voi-380M | 2% | 0% |

Text length also matters. pritamdeb68 was trained on snippets of 5–100 words. It scores an AUROC of 0.977 on short texts (50–152 words) but only 0.75 on longer ones.

**Caveats.**
- In Defactify, the human texts are scraped New York Times pages, some with site boilerplate. The AI texts are cleanly formatted articles. Part of the signal may therefore come from format rather than authorship.
- ChatGPT-Detector-Bias has only 91 TOEFL essays, so the per-source rates have wide uncertainty (±~10 points).
- desklib is about 30× slower than the RoBERTa-base models: 39 minutes versus about 70 seconds for 1,949 texts on an Apple M-series GPU.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter nbconvert --to notebook --execute --inplace ai_detector_eval.ipynb
```

The notebook reuses `results/scores.csv` if it exists. Delete that file, or set `RECOMPUTE = True`, to re-score all texts. It runs on CUDA (for example Colab), Apple MPS, or CPU. On Colab, clone the repo, `pip install -r requirements.txt`, and run all cells.
