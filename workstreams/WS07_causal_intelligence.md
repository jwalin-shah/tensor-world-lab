# WS07 — Causal Discovery and Active Experimentation

- **ID:** `WS07`
- **Initial Deliverable:** Hidden-variable inference, interventions, and active experimentation environments
- **Status:** Scoped

## Research Questions
1. How effectively can models distinguish causal structure from spurious correlation when given access to interventions?
2. How much faster does active experimental design (maximizing information gain over structural hypotheses) recover hidden variables compared to passive observation?

## Existing Literature
- Pearl (2009), *Causality*; Peters, Janzing & Schölkopf (2017), *Elements of Causal Inference*; NOTEARS (Zheng et al. 2018); active causal discovery literature. See `registry/sources.yaml`.

## Established Results & Unresolved Questions
- **Established:** Observational data alone identifies causal graphs only up to Markov equivalence classes; interventions break equivalence.
- **Unresolved:** Scaling active interventional discovery to systems with unobserved confounders and continuous latent variables.

## Relevant Open-Source Implementations
- `causal-learn`, `dowhy`, `networkx` SCM simulators (reuse before building custom).

## Reproduction Opportunities
- Synthetic Structural Causal Model (SCM) benchmark with hidden confounders and budget-constrained interventions.

## Proposed Hypotheses
- **H-WS07-1:** Information-gain active intervention policies recover true causal DAGs in $O(\log N)$ fewer interventions than random exploration.

## Dependencies
- `WS02`, `WS06`, `WS11`.

## Implementation Tasks
- `WP-017`: Hidden-variable SCM benchmark (Family 9) + passive vs. interventional baseline.
- `WP-018`: Active information acquisition benchmark (Family 10).

## Evaluation Criteria
- Structural Hamming Distance (SHD), interventional prediction accuracy, experiments-to-identification.

## Educational Prerequisites
- Probability, Bayes' rule, DAGs, do-calculus.

## Estimated Compute Requirements
- Tier 0 (Local M5 Pro CPU, `$0`).
