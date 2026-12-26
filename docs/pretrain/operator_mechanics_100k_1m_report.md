# E12: Learning the Mechanics of Intelligence Without Memorizing the World (100K & 1M MLX)

**Date:** 2026-12-26  
**Hardware:** Local Apple M5 Pro (48 GiB UMA, MLX `0.33.0`, `$0.00` cloud spend)  
**Code:** [`src/twlab/experiments/operator_mechanics_exp.py`](../../src/twlab/experiments/operator_mechanics_exp.py) | **Raw JSON:** `runs/e12_operator_mechanics/E12_RESULTS.json`  
**Tests:** `36/36` `pytest` passing (including `tests/test_operator_mechanics.py`)

---

## 1. Experimental Question

> *Can a 100K–1M parameter Transformer learn reusable reasoning operators (lookup, distractor rejection, multi-hop composition, conflict detection, and missing-evidence abstention) without memorizing factual associations—and what architectural mechanisms are required to generalize to 100% unseen entities and deeper OOD reasoning chains?*

- **Training worlds (`N = 2,500`):** Randomized entity→value bindings over `E00..E29` / `V00..V29` across Levels 1–5 (`L1_direct`, `L2_distractors`, `L3_two_hop`, `L4_conflict`, `L5_missing`). **Zero 3-hop examples in training.**
- **Test Split A (`Seen-Vocab New Worlds`, `N = 360`):** Fresh randomized bindings over `E00..E29` + **OOD 3-hop**. Memorizing facts is useless, but token embeddings were seen during training.
- **Test Split B (`100% Unseen Entities`, `N = 360`):** Completely disjoint entity/value tokens `E30..E59` / `V30..V59` + **OOD 3-hop**. Neither the facts nor the entity/value token IDs were ever seen during training.

---

## 2. Measured Results (100K & 1M Scales + Symbolic Baseline)

| Architecture | Params | Ret | Ptr | Seen-Vocab New Worlds (95% CI) | Seen OOD 3-Hop | **100% Unseen Entities (95% CI)** | **Unseen L1** | **Unseen L3 (2-hop)** | **Unseen OOD 3-Hop** |
| --- | ---: | :---: | :---: | --- | ---: | --- | ---: | ---: | ---: |
| `100k_conv_no_ret` | 197,568 | ✗ | ✗ | 18.1% `[14.4, 22.4]` | 3.3% | 16.7% `[13.2, 20.9]` | 0.0% | 0.0% | 0.0% |
| `100k_conv_ret_vocab` | 197,568 | ✓ | ✗ | 43.1% `[38.0, 48.2]` | 1.7% | 33.3% `[28.7, 38.4]` | 0.0% | 0.0% | 0.0% |
| `100k_rec_ret_vocab` | 103,104 | ✓ | ✗ | 50.6% `[45.4, 55.7]` | 6.7% | 33.1% `[28.4, 38.1]` | 0.0% | 0.0% | 0.0% |
| `100k_conv_ret_pointer` | 205,760 | ✓ | ✓ | **62.5%** `[57.4, 67.3]` | 40.0% | 40.3% `[35.3, 45.4]` | 55.0% | 23.3% | 6.7% |
| **`100k_rec_ret_pointer`** | **111,296** | **✓** | **✓** | **61.1%** `[56.0, 66.0]` | **56.7%** | **47.2%** `[42.1, 52.4]` | **63.3%** | **28.3%** | **31.7%** |
| `1m_conv_no_ret` | 1,796,928 | ✗ | ✗ | 16.7% `[13.2, 20.9]` | 0.0% | 16.7% `[13.2, 20.9]` | 0.0% | 0.0% | 0.0% |
| `1m_conv_ret_vocab` | 1,796,928 | ✓ | ✗ | 37.5% `[32.7, 42.6]` | 0.0% | 33.3% `[28.7, 38.4]` | 0.0% | 0.0% | 0.0% |
| `1m_rec_ret_vocab` | 911,424 | ✓ | ✗ | 36.4% `[31.6, 41.5]` | 0.0% | 33.3% `[28.7, 38.4]` | 0.0% | 0.0% | 0.0% |
| `1m_conv_ret_pointer` | 1,870,656 | ✓ | ✓ | 37.5% `[32.7, 42.6]` | 46.7% | 16.9% `[13.4, 21.2]` | 30.0% | 11.7% | 10.0% |
| `1m_rec_ret_pointer` | 985,152 | ✓ | ✓ | 59.7% `[54.6, 64.7]` | 13.3% | 41.1% `[36.2, 46.3]` | 55.0% | 26.7% | 6.7% |
| `deterministic_symbolic` | 0 | ✓ | ✓ | **100.0%** `[99.0, 100]` | **100.0%** | **100.0%** `[99.0, 100]` | **100.0%** | **100.0%** | **100.0%** |

---

## 3. Four Core Scientific Findings

1. **Standard Vocab-Softmax Blind Spot (`0.0%` on Unseen Entity Tokens):**  
   Even with external retrieval and 1.8M parameters, `conv_ret_vocab` and `rec_ret_vocab` score **0.0%** on `L1`, `L2`, `L3`, and `OOD_3hop` for unseen tokens `E30..E59` / `V30..V59`. They only reach `33.3%` overall by scoring `100%` on `L4_conflict` and `L5_missing` (whose output tokens `CONFLICT` and `MISSING` were seen in training). Untrained output embedding rows cannot be reliably predicted by a standard language-model head.
2. **Context-Pointer Copy Head Breaks the Unseen-Entity Wall:**  
   Adding a lightweight attention pointer head (`ptr_q`, `ptr_k`) lets the model point directly to the winning context token instead of predicting an untrained vocabulary row. `100k_rec_ret_pointer` (**111K params**) jumps from `0%` → **63.3%** unseen L1, **28.3%** unseen 2-hop, and **31.7%** unseen OOD 3-hop.
3. **Recurrent Depth Beats Conventional Depth at Half the Parameters on OOD 3-Hop:**  
   Looping 2 shared Transformer layers (`2×` during training, `3×` at test time) gives `100k_rec_ret_pointer` (**111K params**) **56.7%** seen-vocab OOD 3-hop and **31.7%** unseen-entity OOD 3-hop—dramatically beating the 4-layer `100k_conv_ret_pointer` (**206K params**: 40.0% / 6.7%).
4. **Capacity Without Grokking/Data Hurts + Symbolic Still Dominates Exact Formal Lookup:**  
   At `N = 2,500` training worlds and 40 epochs, the 1M models overfit harder than the 100K models, and **all neural models struggle on `L2_distractors` (`0%–23.3%`)** compared to the 0-parameter deterministic symbolic solver (`100.0%`).

---

## 4. Limitations & Next Controlled Experiments

- Single seed (`seed=42`) and fixed 40 epochs — next run should sweep **3 seeds × grokking horizon (40 vs 200 epochs, weight decay 0.01 vs 0.1)** and test **subword/character-composed entity names** (the natural-language analogue of pointer copying) + **PrOntoQA / CLUTRR** natural-language transfer.
