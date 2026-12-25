# Benchmark Suite & Scientific Knowledge Benchmark Specification (WS05 / WS10 / WS11)

## 1. Progressive 12-Family Benchmark Suite

Every benchmark documents **what success demonstrates** and **what success does NOT demonstrate**, combining real scientific knowledge with procedurally generated splits to separate memorization from generalization.

| # | Benchmark Family | Primary Workstreams | Implementation Status | What Success Demonstrates | What Success Does NOT Demonstrate |
| - | ---------------- | ------------------- | --------------------- | ------------------------- | --------------------------------- |
| 1 | Exact mathematical computation | WS01, WS10 | Planned (`WP-011`) | Exact arithmetic/algebraic rule execution without drift | General world modeling or noisy perception |
| 2 | Relational deduction | WS01, WS05 | **Implemented (`reachability_v1`)** | Multi-hop transitive & relational closure across unseen topologies | Discovery of unknown rules from raw sensory streams |
| 3 | Algorithmic generalization | WS03, WS05 | Planned (`WP-012`) | Length/depth/size extrapolation (CLRS-style algorithms) | Real-world semantic grounding |
| 4 | Unfamiliar rule acquisition | WS02, WS05 | Planned (`WP-013`) | Few-shot induction of novel symbolic/structural rules (ARC-style) | Long-horizon memory retention |
| 5 | External scientific knowledge application | WS04, WS05 | **Specified below (`WP-007`)** | Applying real scientific laws/facts to novel quantitative & qualitative problems | Purely latent sensory prediction |
| 6 | Associative memory & interference | WS04 | Planned (`WP-014`) | High-capacity key-value retrieval under interference and continual updates | Algorithmic recursion |
| 7 | Compositional abstraction | WS02, WS05 | Planned (`WP-015`) | Reusing learned sub-concepts in unseen combinations | Active experimental design |
| 8 | Predictive state modeling | WS06 | Planned (`WP-016`) | Latent future-state prediction without pixel-level reconstruction (JEPA-style) | Causal identifiability under confounding |
| 9 | Hidden-variable inference | WS07 | Planned (`WP-017`) | Inferring unobserved latents from partial observations | Optimal active exploration |
| 10 | Active information acquisition | WS07 | Planned (`WP-018`) | Choosing informative interventions to disambiguate causal hypotheses | Embodied motor control |
| 11 | Digital environment diagnosis & control | WS08 | Planned (`WP-019`) | Grounded terminal/file/UI diagnosis, tool use, and verifiable state transitions | Physical dynamics / continuous control |
| 12 | Physical environment prediction & control | WS09 | Planned (`WP-020`) | Continuous dynamics, sensor fusion, and closed-loop physical control | Abstract symbolic theorem proving |

---

## 2. Scientific Knowledge Benchmark Specification (`SciKnow-TWL v1`, Milestone Item #7)

### 2.1 Research Objective
Evaluate whether a system can **apply real, verifiable scientific laws** (dimensional analysis, conservation laws, stoichiometry, thermodynamics, Mendelian/population genetics, and circuit laws) to **procedurally parameterized, unseen problem instances**—preventing static-QA memorization while grounding tasks in real science.

### 2.2 Structure & Anti-Memorization Design
- **Domain Modules (v1):**
  1. *Classical Mechanics & Conservation* (energy/momentum conservation, projectile/orbital scaling)
  2. *Chemical Stoichiometry & Equilibrium* (balanced equations, limiting reagent, ideal gas / Le Chatelier perturbations)
  3. *Genetics & Population Biology* (Hardy-Weinberg equilibrium, Mendelian dihybrid crosses, Bayesian pedigree inference)
  4. *Linear Circuits & Dimensional Consistency* (Kirchhoff's laws, unit/dimension verification)
- **Three Splits per Domain:**
  1. `id-known-values`: Standard textbook parameter ranges.
  2. `ood-perturbed-units`: Unfamiliar magnitudes, mixed SI/non-SI unit conversions, and irrelevant distractor variables.
  3. `counterfactual-law`: Explicit modification of a physical constant or constraint in the prompt (tests reasoning vs. memorized numerical answers).

### 2.3 Independent Grader Specification
- **Numeric Equivalence:** Symbolic + floating-point tolerance (`rtol=1e-3`) with mandatory **unit verification** (e.g., via dimensional exponent vectors `[M, L, T, I, Theta, N, J]`).
- **Conservation/Constraint Checks:** Independent verifier checks physical invariants (mass balance, charge balance, energy conservation) directly on predicted states.
- **Calibration:** Systems must output confidence or abstain when a problem is underdetermined (detecting unsolvable/missing-variable traps).

### 2.4 What Success Demonstrates vs. Does Not Demonstrate
- **Demonstrates:** Grounded application of scientific constraints, dimensional reasoning, resistance to surface-level memorization, and calibrated abstention on underdetermined systems.
- **Does NOT Demonstrate:** Autonomous scientific discovery from raw noisy lab instruments or open-ended experimental design (covered by Families 9–10).

### 2.5 Acceptance Criteria for Implementation (`WP-014` / Next Batch)
- Minimum 200 procedurally verified items per domain (800 total) with SHA-256 dataset versioning.
- Zero overlap between model code and symbolic/unit verifier.
- Baseline evaluation comparing exact symbolic solver, small neural/LLM baseline, and neuro-symbolic hybrid.
