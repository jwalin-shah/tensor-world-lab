# WS06 — JEPA and Predictive World Models

- **ID:** `WS06`
- **Initial Deliverable:** JEPA-style latent predictive learning prototype on controlled dynamics
- **Status:** Scoped

## Research Questions
1. When does predicting in latent space (JEPA) outperform pixel/observation-level reconstruction on downstream planning and OOD state shifts?
2. What anti-collapse mechanisms (EMA target encoder, VICReg, stop-gradient) are strictly necessary in minimal dynamical environments?

## Existing Literature
- Yann LeCun (2022), *A Path Towards Autonomous Machine Intelligence*; I-JEPA (Assran et al. 2023); V-JEPA (Bardes et al. 2024); V-JEPA 2 (2025); DreamerV3 (Hafner et al. 2023). See `registry/sources.yaml`.

## Established Results & Unresolved Questions
- **Established:** Latent predictive encoders avoid wasting capacity on unpredictable pixel noise.
- **Unresolved:** Preventing subtle representation collapse in action-conditioned multi-step rollouts without expensive negative sampling or reconstruction losses.

## Relevant Open-Source Implementations
- Meta FAIR `ijepa`, `jepa` (V-JEPA), `vjepa2` (audit before implementing custom code).

## Reproduction Opportunities
- Minimal 2D gridworld / pendulum action-conditioned JEPA vs. pixel autoencoder baseline.

## Proposed Hypotheses
- **H-WS06-1:** On environments with stochastic visual distractors, a latent JEPA predictor maintains accurate multi-step planning while a pixel-reconstruction world model degrades.

## Dependencies
- `WS02`, `WS03`, `WS11`.

## Implementation Tasks
- `WP-016`: Predictive state modeling benchmark (Family 8) + minimal action-conditioned JEPA vs. reconstruction baseline.

## Evaluation Criteria
- Multi-step latent rollout probe accuracy, representation rank (collapse diagnostic), planning success rate under distractors.

## Educational Prerequisites
- `M01`, `M03`, self-supervised learning, EMA target networks.

## Estimated Compute Requirements
- Tier 0 (Local M5 Pro MPS for 2D/low-dim environments, `$0`); Tier 1/2 only if scaling to video benchmarks (requires authorization).
