# SparseSight final run — numbers for the report

- Split: EgoTextVQA-Outdoor **test**, 3898 questions, 555 videos. GPU: NVIDIA A100-SXM4-80GB.
- Model Qwen/Qwen2.5-VL-3B-Instruct @ 66285546, bf16, 16 frames, 8,064 visual tokens, greedy, max 32 new tokens.
- Unpruned EM **0.162** [+0.150, +0.175], ANLS 0.249.

## Accuracy (exact match)

| keep | tokens | uniform | random_mean | temporal_patch | temporal_frame_none |
|---|---|---|---|---|---|
| 50% | 4032 | 0.134 | 0.148 | 0.151 | 0.142 |
| 25% | 2016 | 0.113 | 0.127 | 0.134 | 0.119 |
| 10% | 806 | 0.081 | 0.095 | 0.113 | 0.090 |

## H1 (primary, pre-specified)

Temporal **patch** − uniform at 10% keep: **+0.032** [+0.024, +0.040]; 191 questions right only with temporal, 65 only with uniform; exact McNemar p = 1.46e-15. **H1 opposite direction (CI above 0).**

| keep_ratio | variant | temporal_em | uniform_em | diff_vs_uniform | ci95_vs_uniform | mcnemar_p_vs_uniform | diff_vs_random_mean | ci95_vs_random_mean |
|---|---|---|---|---|---|---|---|---|
| 0.500 | patch | 0.151 | 0.134 | 0.017 | [+0.010, +0.024] | 0.000 | 0.003 | [-0.002, +0.008] |
| 0.500 | frame_none | 0.142 | 0.134 | 0.007 | [-0.001, +0.016] | 0.070 | -0.006 | [-0.012, +0.000] |
| 0.250 | patch | 0.134 | 0.113 | 0.021 | [+0.014, +0.029] | 0.000 | 0.007 | [+0.001, +0.013] |
| 0.250 | frame_none | 0.119 | 0.113 | 0.006 | [-0.003, +0.016] | 0.176 | -0.008 | [-0.015, -0.000] |
| 0.100 | patch | 0.113 | 0.081 | 0.032 | [+0.024, +0.040] | 0.000 | 0.018 | [+0.010, +0.025] |
| 0.100 | frame_none | 0.090 | 0.081 | 0.009 | [-0.001, +0.019] | 0.048 | -0.006 | [-0.013, +0.002] |

## Ablation 2 (patch level − frame level)

| keep_ratio | frame_variant | patch_em | frame_em | diff_patch_minus_frame | ci95 | patch_only_right | frame_only_right | mcnemar_p |
|---|---|---|---|---|---|---|---|---|
| 0.500 | frame_none | 0.151 | 0.142 | 0.009 | [+0.002, +0.016] | 113 | 77 | 0.011 |
| 0.250 | frame_none | 0.134 | 0.119 | 0.015 | [+0.006, +0.024] | 171 | 113 | 0.001 |
| 0.100 | frame_none | 0.113 | 0.090 | 0.023 | [+0.013, +0.034] | 213 | 122 | 0.000 |

## Uniform − random (3-seed mean)

| keep_ratio | uniform_em | random_mean_em | random_seed_sd | diff_uniform_minus_random | ci95 |
|---|---|---|---|---|---|
| 0.500 | 0.134 | 0.148 | 0.003 | -0.014 | [-0.020, -0.007] |
| 0.250 | 0.113 | 0.127 | 0.001 | -0.014 | [-0.021, -0.008] |
| 0.100 | 0.081 | 0.095 | 0.002 | -0.015 | [-0.021, -0.008] |

## Exact match by reference-answer length

| answer_length | n | unpruned | uniform_0.1 | temporal_patch_0.1 | temporal_frame_none_0.1 |
|---|---|---|---|---|---|
| 1 word | 619 | 0.439 | 0.271 | 0.349 | 0.270 |
| 2 words | 876 | 0.221 | 0.104 | 0.147 | 0.115 |
| 3 words | 607 | 0.157 | 0.059 | 0.099 | 0.082 |
| >3 words | 1796 | 0.039 | 0.011 | 0.020 | 0.018 |

## Exact match by question type

| question_type | n | unpruned | uniform_0.1 | temporal_patch_0.1 | temporal_frame_none_0.1 |
|---|---|---|---|---|---|
| description | 1125 | 0.272 | 0.124 | 0.186 | 0.132 |
| direction | 776 | 0.070 | 0.050 | 0.058 | 0.049 |
| intention reasoning | 650 | 0.166 | 0.074 | 0.103 | 0.109 |
| location | 1207 | 0.131 | 0.070 | 0.095 | 0.072 |
| others | 140 | 0.036 | 0.036 | 0.036 | 0.043 |

## Temporal: share of kept tokens in the first / last 2-frame group

| condition | first_group_share | last_group_share |
|---|---|---|
| temporal_frame_none_0.1 | 0.190 | 0.238 |
| temporal_frame_none_0.25 | 0.161 | 0.171 |
| temporal_frame_none_0.5 | 0.137 | 0.130 |
| temporal_patch_0.1 | 0.125 | 0.124 |
| temporal_patch_0.25 | 0.125 | 0.125 |
| temporal_patch_0.5 | 0.125 | 0.125 |

## H2 (answer-text completeness)

Answer text located by OCR in 134 of 600 candidate questions (unpruned EM 0.560 there). Within the same question and budget, the more complete condition scores **+0.064** EM [+0.034, +0.093] higher than the less complete one → **H2 supported (CI above 0)**. Matches are automatic (spot-check `h2_review.csv`).

| keep_ratio | questions | mean_em_gain_more_complete | ci95 |
|---|---|---|---|
| 0.500 | 134 | 0.052 | [+0.018, +0.090] |
| 0.250 | 133 | 0.073 | [+0.031, +0.112] |
| 0.100 | 133 | 0.068 | [+0.028, +0.108] |
| pooled | 400 | 0.064 | [+0.034, +0.093] |

| keep_ratio | completeness_bin | exact_match | n |
|---|---|---|---|
| 0.100 | 0 | 0.198 | 207 |
| 0.100 | (0, 0.5] | 0.301 | 509 |
| 0.100 | (0.5, 1) | 0.453 | 75 |
| 0.100 | 1 | 0.308 | 13 |
| 0.250 | 0 | 0.207 | 82 |
| 0.250 | (0, 0.5] | 0.389 | 519 |
| 0.250 | (0.5, 1) | 0.485 | 99 |
| 0.250 | 1 | 0.567 | 104 |
| 0.500 | 0 | 0.129 | 31 |
| 0.500 | (0, 0.5] | 0.413 | 184 |
| 0.500 | (0.5, 1) | 0.475 | 381 |
| 0.500 | 1 | 0.529 | 208 |

## Speed

25 questions × 3 repeats on NVIDIA A100-SXM4-80GB. Prefill is 13% of unpruned end-to-end time, so the end-to-end speedup from pruning before the LLM is capped near 1.16× (Amdahl). Peak memory barely moves because the full visual embeddings are built before pruning.

| condition | visual_tokens | preprocess_s_mean | vision_s_mean | select_s_mean | prefill_s_mean | decode_s_mean | end_to_end_s_mean | speedup_prefill | speedup_end_to_end | peak_alloc_gb_mean |
|---|---|---|---|---|---|---|---|---|---|---|
| unpruned | 8064 | 0.746 | 1.084 | 0.007 | 0.317 | 0.205 | 2.359 | 1.000 | 1.000 | 8.940 |
| uniform_0.5 | 4032 | 0.746 | 1.084 | 0.004 | 0.153 | 0.196 | 2.183 | 2.073 | 1.081 | 8.459 |
| random_0.5_seed17 | 4032 | 0.746 | 1.084 | 0.005 | 0.153 | 0.211 | 2.198 | 2.072 | 1.073 | 8.459 |
| temporal_patch_0.5 | 4032 | 0.746 | 1.084 | 0.005 | 0.153 | 0.194 | 2.182 | 2.072 | 1.081 | 8.459 |
| temporal_frame_none_0.5 | 4032 | 0.746 | 1.084 | 0.005 | 0.153 | 0.210 | 2.198 | 2.069 | 1.073 | 8.459 |
| uniform_0.25 | 2016 | 0.746 | 1.084 | 0.003 | 0.081 | 0.209 | 2.124 | 3.896 | 1.111 | 8.218 |
| random_0.25_seed17 | 2016 | 0.746 | 1.084 | 0.003 | 0.081 | 0.211 | 2.125 | 3.905 | 1.110 | 8.218 |
| temporal_patch_0.25 | 2016 | 0.746 | 1.084 | 0.004 | 0.081 | 0.192 | 2.107 | 3.902 | 1.120 | 8.218 |
| temporal_frame_none_0.25 | 2016 | 0.746 | 1.084 | 0.004 | 0.081 | 0.213 | 2.127 | 3.904 | 1.109 | 8.218 |
| uniform_0.1 | 806 | 0.746 | 1.084 | 0.002 | 0.048 | 0.183 | 2.064 | 6.575 | 1.143 | 8.061 |
| random_0.1_seed17 | 806 | 0.746 | 1.084 | 0.003 | 0.049 | 0.185 | 2.066 | 6.522 | 1.142 | 8.061 |
| temporal_patch_0.1 | 806 | 0.746 | 1.084 | 0.003 | 0.048 | 0.190 | 2.071 | 6.550 | 1.139 | 8.086 |
| temporal_frame_none_0.1 | 806 | 0.746 | 1.084 | 0.003 | 0.048 | 0.212 | 2.093 | 6.563 | 1.127 | 8.086 |

## Caveats to state

- Uniform = evenly spaced indices in reading order inside each 2-frame group (on the 42-wide grid at 50% this is every other column).
- Exact match punishes long reference answers (see the answer-length table); ANLS is reported alongside.
- Hyphen rule: "UHAUL" vs "u-haul" scores 0 (the metric was frozen before results).
- Videos were stored on a private Google Drive for Colab, not only on course machines.
- Selection happens after the vision encoder, so vision cost and peak memory are not reduced.