# Quantisation Drift, Distillation and Evaluation Reliability in Small Language Models

**Author:** Xiangyu Zheng · **Updated:** January 2027 · **Type:** preliminary technical note, not peer reviewed  
**Files:** [PDF version](SLM_Compression_Reliability_Technical_Note.pdf) · [metrics](data/summary_metrics.json) · [figure script](scripts/generate_figures.py)

## Background

I built a local pipeline that labels English corporate news (1.78 million articles, 2018–2026) on one workstation. It first decides whether an article is really about a given company, then assigns an event type, a sentiment score and a signal strength. To keep it local, I trained small models (0.6B–4B parameters) on labels from stronger teacher models.

This note records what went wrong along the way. It covers four questions: whether a 4-bit model gives the same answers as its BF16 version, how much the teacher matters, how small the student can be, and what happens to rare classes.

## Summary

1. **4-bit and BF16 versions of the same model often disagreed.** A 9B teacher served in 4-bit matched its BF16 version on all three fields for only 64.7–71.1% of articles. With the serving layer removed and one article at a time, agreement was still only 73.5–74.0%. Distilled BF16 students gave the same output on two hardware platforms 96.6–99.6% of the time.
2. **A better teacher mattered more than more data.** With the same Qwen3-1.7B student and one training pass, 9,585 labels from a stronger teacher gave 82.0% blind accuracy, against 54.8% from 115,000 labels by the 4-bit teacher. The final student reached 85.4%.
3. **Going above 1.7B gave no clear gain in blind accuracy.** The 4B student scored 84.8% at about half the speed, although it did agree with the teacher more often (72.7% against 69.2%).
4. **Rare classes were unpredictable.** After oversampling, F1 on the six rarest of 14 themes ranged from 0% to 95%.
5. **Stable predictions can hide changed explanations.** In a 30-article pilot, 28 first-token predictions survived simulated 4-bit rounding, but the token attributions behind them changed substantially.

All blind judgments in this note come from one LLM judge (Claude), not from people.

## 1. Setup

**Tasks.** Prompts are short and carry no instructions, so the task is learned in the weights.

| Task | Input | Output |
|---|---|---|
| Relevance | Company, title, first 600 characters | `YES` or `NO` |
| Three fields | Company, title, first 500 characters | Event type (7 classes), sentiment (−1 to +1), signal strength (3 levels) |
| Multi-task | As above, plus up to five other companies | The three fields with an added `leadership` event type, any of 14 themes, and the effect on each other company (−2 to +2) |

A made-up example of the multi-task output is `product|+0.4|medium|ai_capex,supply_chain|+1,0`.

**Agreement and accuracy.** Two outputs agree only if the event type, the strength and the sentiment band (five bands) all match. Blind accuracy is more lenient: the judge could accept more than one event type or strength where the definitions allow it (155 of 240 articles), and sentiment counts as correct within 0.2. The two measures should not be compared directly.

**Test data.** There are two label test sets, 2,002 articles in total. The *corpus-mix* set (1,000) keeps the company and year mix of the full corpus, and the *year-balanced* set (1,002) has 167 articles per year for 2021–2026. They were kept out of training by exact URL only, so 98 of them still had a near-duplicate in the training data. Leaving those 98 out keeps the main student's agreement with its teacher at 69.2%.

**Training.** Students were trained with LoRA (rank 16) in BF16 on one NVIDIA RTX PRO 6000, then merged and run in BF16 with MLX on a MacBook Pro (M5 Pro, 48 GB). Reasoning traces were switched off. Each configuration was trained once, so the results do not show how much they would vary between training runs.

## 2. Does 4-bit serving give the same answers as BF16?

I compared two teacher candidates served in 4-bit on a Mac (LM Studio) with the BF16 version of the same checkpoint on a GPU.

| Model | Comparison | Test set | All three fields | Event | Sentiment band | Strength |
|---|---|---|---:|---:|---:|---:|
| Qwen3.5-9B | 4-bit, repeated run | Year-balanced | 93.0% | 98.1% | 96.4% | 96.9% |
| | 4-bit vs BF16 | Corpus-mix | **71.1%** | 87.8% | 83.7% | 89.3% |
| | 4-bit vs BF16, two runs | Year-balanced | **64.7–65.3%** | 85.1–85.3% | 80.3–80.5% | 86.4–87.3% |
| Gemma-4-E4B | 4-bit, repeated run | Year-balanced | 98.2% | 99.8% | 98.7% | 99.5% |
| | 4-bit vs BF16 | Corpus-mix | **74.2%** | 93.2% | 83.9% | 90.8% |
| | 4-bit vs BF16, two runs | Year-balanced | **70.2%** | 92.6–92.8% | 80.1–80.5% | 88.3% |

These rows mix two causes, because LM Studio and the GPU code differ in more than bit-width. LM Studio also ran at temperature 0.05, while the GPU runs were greedy. I therefore repeated the Qwen3.5-9B comparison on 200 articles per test set, one article at a time:

- **Same 4-bit weights, different software:** `mlx_lm` and LM Studio agreed on 83.5–86.0%.
- **Different precision, no LM Studio:** 4-bit `mlx_lm` and BF16 on the GPU, both greedy, agreed on 73.5–74.0%.

Software alone therefore changes some answers, and a larger gap remains once LM Studio is removed. The second comparison still crosses from Mac to GPU, and I did not run the 9B teacher in BF16 on the Mac. The distilled students suggest that this step matters less: in BF16, they gave identical text on both platforms for 98.1–99.6% of articles on single tasks and 96.6–97.7% on the multi-task output. Dutta et al. (2024) report the same kind of hidden answer changes in quantised models whose overall accuracy holds.

![Figure 1: Output agreement, and the blind audit of candidate teachers](figures/fig1_quantization_runtime_parity.png)

### Do the explanations survive quantisation? A 30-article pilot

Matching outputs do not show that a model still relies on the same words. I used Integrated Gradients (Sundararajan et al., 2017; Captum implementation, 16 steps) on the Qwen3-1.7B student to explain its first output token, before and after rounding its weights.

| Rounding | Same first token | Cosine similarity, mean (median) | Rank correlation, mean | Overlap of top 10 tokens |
|---|---:|---:|---:|---:|
| 8-bit, 30 articles | 30/30 | 0.855 (0.956) | 0.866 | 0.696 |
| 4-bit, the 28 with an unchanged prediction | 28/30 | 0.137 (0.155) | 0.444 | 0.330 |

This motivates further work but does not prove anything yet. The 4-bit cosine varies widely between articles (standard deviation 0.57), and I ran no convergence or perturbation check, so unstable gradients could explain part of the change. The two bit-widths also used different rounding schemes (symmetric and affine), and the rounding was simulated in full precision rather than run on a real 4-bit engine.

## 3. Which teacher should the students learn from?

Since the local 4-bit teachers disagreed with their own BF16 versions on 26–35% of articles, I checked which teacher was right. Eight local candidates gave different answers on 1,375 of the 2,002 test articles and the same answer on 627. The judge labelled 200 articles from the first group and 40 from the second, reading only the article, and I weighted the two groups back to the full set.

| Teacher | Precision | Where candidates disagree (200) | Where they agree (40) | Full set, estimated |
|---|---|---:|---:|---:|
| Qwen3.5-9B | 4-bit | 38.0% | 85.0% | 52.7% |
| Gemma-4-E4B | 4-bit | 43.5% | 85.0% | 56.5% |
| Gemma-4-E4B | BF16 | 45.0% | 85.0% | 57.5% |
| Qwen3.5-35B-A3B | BF16 | 49.0% | 82.5% | 59.5% |
| Qwen3.5-9B | BF16 | 47.5% | 87.5% | 60.0% |
| Qwen3.5-27B | BF16 | 49.5% | 87.5% | 61.4% |
| Qwen3.8-27B | BF16 | 60.0% | 87.5% | 68.6% |
| Gemma-4-31B | BF16 | 65.0% | 87.5% | 72.0% |
| **Gemini Decision 1** | API | 83.0% | 85.0% | **83.6%** |

- **4-bit serving cost accuracy as well as agreement.** Moving Qwen3.5-9B from 4-bit in LM Studio to BF16 on the GPU raised estimated accuracy by 7.3 points (95% interval 3.1 to 11.4). The software changed too, so this is not a pure precision effect.
- **Batching articles into one API call made labels unstable, not worse.** Sending ten articles per call matched one-at-a-time labels on only 57.2% of articles. On the 200 disputed articles the batched labels were at least as accurate (86.5% against 80.0%, using the most likely sentiment level). However, repeating single calls gave identical labels on all 500 articles I re-ran, while putting the same articles next to different neighbours kept only 73.0% of batched labels. I chose single calls so that a label does not depend on its neighbours.

## 4. How much do the teacher, the data and the student size matter?

### Teacher and data size (Qwen3-1.7B student)

| Teacher | Training rows | Passes | Exact agreement with API teacher (2,002) | Blind accuracy (240) |
|---|---:|---:|---:|---:|
| 4-bit Qwen3.5-9B | 115,000 | 1 | 32.0% | 54.8% |
| API teacher | 9,585 | 1 | 57.3% | 82.0% |
| API teacher | 9,585 | 3 | 63.5% | 80.8% |
| API teacher | 54,765 | 2 | 68.0% | 84.8% |
| API teacher, sampled labels | 109,530 | 1 | 64.8% | 88.2% |
| **API teacher (selected)** | **96,816** | **2** | **69.2%** | **85.4%** |

Changing the teacher gave most of the gain, even with about one-twelfth of the rows. Rows include repeats: the 115,000 contain 63,312 distinct examples, and the 96,816 contain 90,628. The 88.2% comes from labels sampled from the teacher's probabilities. I did not select it because its lead rests on four of the 40 articles where the candidates agreed, and its sentiment matched the teacher less often (92.2% within 0.2, against 97.4% for ordinary labels on the same articles).

### Student size (96,816 labels, 2 passes)

| Student | Blind accuracy (240) | Agreement with teacher (2,002) | Relevance accuracy (496) | Articles per second |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 81.1% | 66.5% | 83.7% | 30–32 |
| Qwen3.5-0.8B | 79.5% | 64.3% | 85.5% | not measured |
| **Qwen3-1.7B (selected)** | **85.4%** | **69.2%** | **86.1%** | **17–21** |
| Gemma-4-E2B | 83.0% | 70.2% | not run | not measured |
| Qwen3-4B | 84.8% | 72.7% | not run | about half of 1.7B |

With only 240 judged articles, small gaps are not conclusive. The blind accuracy of 1.7B and 4B cannot be separated (95% interval for the difference: −2.3 to +3.7 points), and the lead of 1.7B over 0.6B is borderline (about 0 to +9). Agreement with the teacher uses all 2,002 articles and does favour 4B, by 3.5 points (1.8 to 5.2). These intervals resample articles, not training runs.

The relevance set is harder than typical traffic: 276 of its 496 articles were picked because two automatic labellers disagreed on them. On the same set the API teacher scored 86.5%, and the earlier student trained on the 9B teacher scored 80.8%.

![Figure 2: Teacher and data size, and student size](figures/fig2_distillation_scaling_pareto.png)

### Rare classes in the multi-task student

I then trained Qwen3-1.7B to predict the 14 themes as well. Repeating the rows that carry a theme or an effect on another company raised overall theme F1 from 70.3% to 76.6%, and all 2,002 outputs could be parsed. The six rarest themes behaved very differently from each other (all 14 are in the metrics file):

| Theme | Training examples | Test examples | F1 before oversampling | F1 after |
|---|---:|---:|---:|---:|
| ai_policy | 151 | 12 | 15% | 29% |
| crypto | 1,166 | 11 | 88% | 92% |
| health_policy | 1,653 | 9 | 94% | 95% |
| export_controls | 401 | 4 | 22% | 20% |
| tariffs_trade | 640 | 3 | 67% | 57% |
| memory_cycle | 640 | 1 | 0% | 0% |

Rarity alone does not explain these results. Crypto and health policy did well with few test examples, while `ai_capex`, the most common theme in the test set (130 examples), started at only 38% and rose to 64%. Two limits apply: F1 here measures agreement with the teacher's labels rather than verified truth, and one to twelve test examples are too few for a reliable score. Ghita et al. (2026) also study pruning and distillation on imbalanced financial news, but without quantisation or attributions.

## 5. Checking an LLM judge before using it

The pipeline also has a news search component, which I evaluated with a local LLM judge on 2,487 query–document pairs (60 queries). Against 150 reference pairs, the first version of the grading instructions gave a Cohen's κ of only 0.414, mainly because "related" and "directly answers the query" were not clearly separated. Defining that boundary raised κ to 0.670. This is probably optimistic, because I revised the instructions after seeing errors on the same 150 pairs, and the reference labels also come from an LLM. A second judge (Qwen3.8-27B) led to the same conclusion: dense and hybrid search tie, and both beat keyword search.

## 6. Limitations

- **One LLM judge.** The blind audit, the relevance set and the search reference labels all come from Claude. No person has checked them yet.
- **Small samples.** The blind audit has 240 articles, only 40 of them from the group where the candidates agreed, and the attribution pilot has 30.
- **Single training runs.** I have not measured variation between training seeds.
- **Precision and software are not fully separated.** A BF16 run of the 9B teacher on the Mac is missing.
- **No pruning.** I tested distillation and quantisation separately, never pruning, distillation and quantisation in sequence.
- **No view of the reasoning.** Turning off reasoning traces made the students fast but left no explanation for a label.

## 7. Open questions

1. When a small model is pruned, distilled and then quantised, which stage damages accuracy, rare classes, calibration and attributions? Chhawri et al. (2025) study the order of these steps, but measure overall quality only.
2. Can matching the teacher's explanations, as KL-XAI does for vision models in KD-EX (Mushtaq et al., 2026), guide distillation and pruning in language models?
3. How do speed and memory trade off against reliability, and which reliability property fails first?

## Reproducing the figures

```bash
pip install matplotlib markdown
python scripts/generate_figures.py   # reads data/summary_metrics.json
python scripts/build_pdf.py          # needs Google Chrome (macOS path)
```

The metrics file holds aggregated results only. News texts and raw model outputs are not included for copyright reasons, so the scores cannot be recomputed from this repository.

## References

- Chhawri, S., Mahadik, R., & Rooj, S. (2025). A Systematic Study of Compression Ordering for Large Language Models. [arXiv:2511.19495](https://arxiv.org/abs/2511.19495)
- Dutta, A., Krishnan, S., Kwatra, N., et al. (2024). Accuracy is Not All You Need. NeurIPS 2024. [arXiv:2407.09141](https://arxiv.org/abs/2407.09141)
- Ghita, L., Desai, D., & Boier, I. (2026). Scaling Laws for Task-Specific LLM Distillation. [arXiv:2606.24747](https://arxiv.org/abs/2606.24747)
- Mushtaq, M., Madden, M. G., & Ullah, I. (2026). KD-EX: A benchmark for evaluating explainability transfer in knowledge distillation. IEEE ICIP 2026, pp. 1–6.
- Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic Attribution for Deep Networks. ICML 2017. [arXiv:1703.01365](https://arxiv.org/abs/1703.01365)
