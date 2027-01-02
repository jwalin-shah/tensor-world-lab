# MemoryDecide results (H200, 2027-01-02)

Raw outputs of the MemoryDecide runs and the CPU side experiments, copied from the H200 droplet before
its deletion. Model weights (`final.pt`) are not in git; they are on the OCI VM under
`~/h200-models/memorydecide/`. Code: `campaign/md_layers.py`, `md_world.py`, `md_run.py`, `cpu_lab/`.

Each run directory holds `result.json` (spec, parameter counts, training summary, final evals,
interventions), `curve.json` (milestone evals) and `log.txt`; `probe.json` where the probe ran.

## Setup

Decoder-only transformers trained from scratch on 70% FineWeb-Edu / 30% DCLM-baseline (bpe_16384,
AdamW, warmup-stable-decay, batch 32 x 1024), plus a synthetic world of 4,000 invented people whose
city and job are each stated 1, 4, 16 or 64 times, in 3 training wordings. Tests: 20-way choice by mean
answer log-probability (chance 5%) on the training wording, a never-trained wording, and never-trained
two-hop questions (person -> country); 500 never-shown people as a leak check.

| Rung | Layers x width | Tokens | Seeds | Designs |
|---|---|---|---|---|
| 1 | 4 x 128 | 60M | 3 | dense, moe, engram |
| 2 | 6 x 256 | 170M | 2 | dense, moe, engram |
| 3 | 8 x 384 | 400M | 2 | dense, moe, engram (+ table sweep, 1 seed) |
| 4 | 10 x 512 | 750M | 3 | dense, moe, engram, moe_engram, dense_large |
| 5 | 12 x 768 | 1.5B | 1 | dense, moe, engram |

moe: 4 top-1 experts. engram: hashed 2/3-gram memory with total parameters matched to moe.
dense_large (15 x 768) matches moe/engram total parameters with all of them active.

## Main grid, rung 4 (mean of 3 seeds)

| Design | Total / active params | bits per byte | cosmopedia nats | city x64 | job x64 | city x64, new wording | two-hop x64 |
|---|---|---|---|---|---|---|---|
| dense | 38M / 38M | 1.306 | 3.288 | 7.6% | 4.1% | 4.3% | 4.7% |
| moe | 103M / 38M | 1.283 | 3.209 | 19.2% | 8.5% | 4.8% | 4.5% |
| engram | 103M / 38M | 1.284 | 3.227 | 15.7% | 16.5% | 3.7% | 5.1% |
| moe_engram | 103M / 38M | 1.279 | 3.191 | 8.7% | 5.7% | 3.2% | 4.4% |
| dense_large | 107M / 107M | 1.250 | 3.096 | 30.9% | 33.2% | 4.9% | 4.5% |

Findings (see caveats below):
1. At equal active parameters, MoE and Engram both beat dense on prediction; a dense model with
   the same total parameters (about 2.8x the compute per token) beats both.
2. Fact recall above chance appears only at rung 4; rungs 1-3 are at chance for every design.
3. No model answers a memorised fact in a wording it never trained on, or chains two facts: recall
   is tied to the trained surface form.
4. Engram holds the facts it recalls: with Engram switched off, or its rows shuffled, city x64 recall
   falls to chance (e.g. seed 0: 11.2% -> 3.2%) and FineWeb-Edu loss rises by about 0.31 nats.
5. MoE experts do not specialise by source: routing is about 25% per expert for every source
   (code and math lean slightly to 2 experts), and removing any one expert raises loss on every source.
6. Engram table size (rung 3, 1 seed): 0.25x / 1x / 4x table gives city x64 6% / 9% / 20% and
   job x64 4% / 4% / 54%; bits per byte 1.380 / 1.373 / 1.359.

## CPU side experiments (`cpu_lab/`)

- `overlap`: share of dev n-gram windows found verbatim in training shards. 32-token windows:
  FineWeb-Edu dev 4.5% (in the training mix), DCLM 1.0%, cosmopedia / python / tinystories <= 0.01%.
  Engram's advantage over dense is as large on the clean sources (cosmopedia, tinystories) as on
  FineWeb-Edu, so it is not explained by this overlap.
- `name_leak`: no invented full name, no country and 2 of 50 jobs (once each) occur in the 11.6 GB of
  training text; but 32 of 200 city names and some first names are real words (Karen, Loan, Local,
  Poles, Milo, ...). Analyses should exclude those people; the generator should filter real words.
- `classifiers`: linear models on word / char n-grams. 7-way source 85-87%, from 200 characters 79-81%;
  FineWeb-Edu vs DCLM 82-83%; DCLM quality-filtered subset vs DCLM 86%.
- `enc_dec` (fixed run; `enc_dec_v1_badinit` had an embedding-init bug and is void): tiny 4 x 192
  models, 5,000 steps. Word-order probe: clm 98%, mlm15 / mlm40 99%, untrained 49%. Source probe:
  clm 82%, mlm15 81%, mlm40 83%, bag of tokens 83%.
- `probe`: per-layer logistic probes for city (200-way) and country. At chance for every model,
  including ones whose 20-way recall is 31%; the probe is underpowered (about 7 training examples per
  city) and needs a redesign before it says anything.

## Caveats

- Rung 5 and table sweep are single seeds. The rung-5 dense model has better bits per byte (1.217)
  but lower city recall (8%) than rung-4 dense_large (31%); unexplained so far.
- FineWeb-Edu dev overlaps training (above); prefer clean-source numbers for headline claims.
- Rung 5 moe/engram and the 2B-token runs (`long/`) were still training when this was written.
