# WS02 — World Representations and Learned Ontologies

- **ID:** `WS02`
- **Initial Deliverable:** Symbolic, graph, sparse tensor, and latent representation comparisons
- **Status:** Scoped (awaiting Milestone 1 verification)

## Research Questions
1. How do symbolic/relational, graph, sparse tensor, and continuous latent representations compare on compositionality and memory efficiency?
2. Can neural models induce discrete relational ontologies from raw observations without pre-specified schemas?

## Existing Literature
- Knowledge graph embeddings (TransE, RotatE, ComplEx); Vector Symbolic Architectures (Kanerva SDM / HRR); object-centric representations (Slot Attention).

## Established Results & Unresolved Questions
- **Established:** Explicit graphs excel at exact structural queries; continuous embeddings excel at similarity and noisy interpolation.
- **Unresolved:** Bridging discrete entity/relation discovery with continuous latent dynamics without brittle hand-engineered grounding.

## Relevant Open-Source Implementations
- PyTorch Geometric, NetworkX, `twlab.data.graph_reasoning` (reusable graph representation baseline).

## Reproduction Opportunities
- Compare dense adjacency tensors vs. sparse edge-list GNNs vs. low-rank embeddings on multi-relation graphs.

## Proposed Hypotheses
- **H-WS02-1:** Low-rank bilinear embeddings fail compositional depth $>2$ unless paired with iterative relational composition.

## Dependencies
- `WS01`, `WS11`.

## Implementation Tasks
- `WP-015`: Representation comparison harness (dense tensor vs. sparse graph vs. latent embedding) on compositional abstraction tasks.

## Evaluation Criteria
- Memory efficiency (facts retained per byte), compositional generalization ratio, and exact-match recovery.

## Educational Prerequisites
- `M01`, `M02`, graph theory, vector spaces.

## Estimated Compute Requirements
- Tier 0 (Local M5 Pro CPU/MPS, `$0`).
