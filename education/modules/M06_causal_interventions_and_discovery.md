# M06 — Causal Interventions and Active Experimental Design

**Workstreams:** WS07, WS12
**Prerequisites:** Probability, DAGs, M01

## 1. Mathematical Derivation
In Pearl's Causal Hierarchy, observational data $P(X)$ identifies a DAG only up to its **Markov equivalence class** (e.g., $X \to Y$ and $Y \to X$ induce identical joint Gaussian distributions). Performing a hard intervention $\text{do}(X_u = c)$ cuts incoming edges into $u$:
- If $\mathbb{E}[X_v \mid \text{do}(X_u = c)] \neq \mathbb{E}[X_v]$, then $u$ is a causal ancestor of $v$.
- **Active experimental design** chooses the node $u^*$ maximizing the number of unresolved skeleton edges oriented per intervention.

## 2. Exercise & Verification
Complete `education/exercises/ex06_causal_interventions.py` and run `TWLAB_EDU_TARGET=student pytest education/tests/test_comprehension.py -k ex06`.
