# Ablation 1 (frame allocation) — numbers for the report

- EgoTextVQA-Outdoor test, 600 questions (first 600 of notebook 05's fixed shuffled order), 360 videos; GPU NVIDIA A100-SXM4-40GB.
- 16 frames = 8 two-frame groups, 8,064 visual tokens; 32 frames = 16 groups, 16,128 tokens; same clip span, 672×1176 per frame.
- The LLM receives the same budget in both arms (2,016, 806 tokens); everything else frozen as in notebook 05.

## 32 frames − 16 frames at the same budget

| contrast | em_32 | em_16 | diff_em | ci95_em | only_32_right | only_16_right | mcnemar_p | diff_anls | verdict |
|---|---|---|---|---|---|---|---|---|---|
| unpruned | 0.185 | 0.177 | 0.008 | [-0.015, +0.033] | 27 | 22 | 0.568 | 0.011 | no significant difference |
| patch @ 2016 | 0.135 | 0.143 | -0.008 | [-0.032, +0.012] | 21 | 26 | 0.560 | -0.006 | no significant difference |
| random (3-seed mean) @ 2016 | 0.135 | 0.141 | -0.006 | [-0.020, +0.008] | — | — | — | -0.003 | no significant difference |
| patch @ 806 | 0.128 | 0.123 | 0.005 | [-0.017, +0.028] | 25 | 22 | 0.771 | -0.007 | no significant difference |
| random (3-seed mean) @ 806 | 0.106 | 0.100 | 0.006 | [-0.006, +0.019] | — | — | — | -0.003 | no significant difference |

## Exact match per condition

| condition | llm_visual_tokens | share_of_arm_tokens | exact_match | em_ci95 | anls |
|---|---|---|---|---|---|
| f16_unpruned | 8064 | 1.000 | 0.177 | [+0.147, +0.209] | 0.267 |
| f16_patch_b2016 | 2016 | 0.250 | 0.143 | [+0.116, +0.170] | 0.233 |
| f16_random_b2016_s17 | 2016 | 0.250 | 0.137 | [+0.110, +0.164] | 0.218 |
| f16_random_b2016_s42 | 2016 | 0.250 | 0.138 | [+0.113, +0.165] | 0.221 |
| f16_random_b2016_s255 | 2016 | 0.250 | 0.148 | [+0.119, +0.179] | 0.229 |
| f16_patch_b806 | 806 | 0.100 | 0.123 | [+0.096, +0.152] | 0.213 |
| f16_random_b806_s17 | 806 | 0.100 | 0.103 | [+0.079, +0.129] | 0.172 |
| f16_random_b806_s42 | 806 | 0.100 | 0.095 | [+0.072, +0.118] | 0.182 |
| f16_random_b806_s255 | 806 | 0.100 | 0.102 | [+0.076, +0.128] | 0.177 |
| f32_unpruned | 16128 | 1.000 | 0.185 | [+0.153, +0.220] | 0.278 |
| f32_patch_b2016 | 2016 | 0.125 | 0.135 | [+0.108, +0.163] | 0.228 |
| f32_random_b2016_s17 | 2016 | 0.125 | 0.125 | [+0.100, +0.151] | 0.212 |
| f32_random_b2016_s42 | 2016 | 0.125 | 0.145 | [+0.118, +0.176] | 0.230 |
| f32_random_b2016_s255 | 2016 | 0.125 | 0.135 | [+0.110, +0.164] | 0.219 |
| f32_patch_b806 | 806 | 0.050 | 0.128 | [+0.103, +0.157] | 0.206 |
| f32_random_b806_s17 | 806 | 0.050 | 0.097 | [+0.073, +0.121] | 0.167 |
| f32_random_b806_s42 | 806 | 0.050 | 0.113 | [+0.090, +0.139] | 0.174 |
| f32_random_b806_s255 | 806 | 0.050 | 0.108 | [+0.085, +0.136] | 0.181 |

## Temporal patch − random (3-seed mean), within each arm

| frames | budget | patch_em | random_mean_em | diff | ci95 |
|---|---|---|---|---|---|
| 16 | 2016 | 0.143 | 0.141 | 0.002 | [-0.014, +0.018] |
| 16 | 806 | 0.123 | 0.100 | 0.023 | [+0.004, +0.043] |
| 32 | 2016 | 0.135 | 0.135 | 0.000 | [-0.017, +0.017] |
| 32 | 806 | 0.128 | 0.106 | 0.022 | [+0.003, +0.040] |

## Cost

Mean seconds per question, single pass: frame decoding + vision encoder 2.53 s (16 frames) vs 3.17 s (32 frames); LLM generation at the same budget 0.23 vs 0.22 s. Twice the frames doubles the vision work even though the LLM sees the same number of tokens.

Consistency: the 16-frame arm matches notebook 05 on 100.0% of 5400 answers.

Caveats: run after the main test run on a fixed subset of test questions (design pre-specified in the proposal); two-frame groups at 32 frames span half the time of those at 16 frames, so per-group quotas halve; random seeds give the variability estimate.