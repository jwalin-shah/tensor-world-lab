# M02 — Exact Relational Deduction, Fixpoints, and GF(2) Linear Invariants

**Workstreams:** WS01, WS05 (Reasoning), WS10 (Verification)
**Prerequisites:** M01 (Tensor contractions and semirings)

---

## 1. Mathematical Derivation

### A. Transitive Closure as a Monotone Fixpoint

Let $E \in \{0, 1\}^{N \times N}$ be a directed graph adjacency matrix. Define the operator $\mathcal{T}_E : \{0,1\}^{N \times N} \to \{0,1\}^{N \times N}$ by:

$$\mathcal{T}_E(R) = H\big(R + R \cdot E\big)$$

Starting from $R^{(0)} = I \lor E$:
1. **Monotonicity:** $R^{(t)} \subseteq R^{(t+1)}$ elementwise (entries only flip $0 \to 1$, never $1 \to 0$).
2. **Finite Termination:** Since $\{0,1\}^{N \times N}$ has at most $N^2$ entries and every simple path has length $\le N - 1$, $R^{(t)}$ reaches the exact least fixpoint $R^* = \mathcal{T}_E(R^*)$ in at most $N$ iterations (or $\lceil \log_2 N \rceil$ iterations using repeated squaring $R^{(t+1)} = H(R^{(t)} + R^{(t)} R^{(t)})$!).

### B. Algebraic GF(2) Invariant Verification

In `~/projects/tensor-logic`, a state transition $T \in \mathbb{Z}_2^{d \times d}$ preserves an invariant subspace $I = \ker(C) = \{v \in \mathbb{Z}_2^d : C v = 0\}$ iff:

$$\forall v \in \ker(C), \quad C (T v) = 0 \pmod 2$$

Rather than testing all $2^d$ states, let $\{b_1, \dots, b_k\}$ be a basis of $\ker(C)$ found by Gauss-Jordan elimination in $O(d^3)$. By linearity over $\mathbb{Z}_2$:

$$\forall v = \sum_i \alpha_i b_i \in \ker(C), \quad C T v = \sum_i \alpha_i (C T b_i) = 0 \iff \forall i,\ C T b_i = 0 \pmod 2$$

If any basis vector $b_i$ fails $C T b_i = 0$, then $b_i$ itself is a **constructive counterexample**!

## 2. Intuitive Explanation

- **Fixpoint deduction** guarantees 100% accuracy on arbitrarily deep chains because it refuses to stop until no new facts can be derived.
- **Nullspace basis checking** exploits linearity to replace exponential brute-force checking ($2^{64}$ states) with polynomial linear algebra ($64^3$ bit ops).

## 3. Tensor Shapes and Parameter Counts

- $E, R^{(t)}$: `(N, N)`, 0 learned parameters.
- $T$: `(d, d)`, $C$: `(m, d)` over $\mathbb{Z}_2$, 0 learned parameters.

## 4. Worked Numerical Example

For a 4-node chain $0 \to 1 \to 2 \to 3$:
- $R^{(0)} = I \lor E$ has paths of length $\le 1$.
- $R^{(1)}$ adds $(0,2)$ and $(1,3)$ (length 2).
- $R^{(2)}$ adds $(0,3)$ (length 3).
- $R^{(3)} = R^{(2)}$ $\implies$ converged in 3 iterations!

## 5. Minimal Executable Demonstration

```bash
python3 -c "
import numpy as np
from twlab.models.tensor_logic import BooleanTensorLogicEngine
eng = BooleanTensorLogicEngine()
adj = eng.adjacency_from_edges(4, [(0,1),(1,2),(2,3)])
tr = eng.transitive_closure(adj)
print('converged:', tr.converged, 'iters:', tr.iterations, '0->3:', tr.reach_matrix[0,3])
"
```

## 6. Exercise & Verification

Complete `education/exercises/ex02_boolean_closure.py`, then run:

```bash
pytest education/tests/test_comprehension.py -k ex02
```

## 7. Common Mistakes

1. **Off-by-one zero-hop convention:** Decide explicitly whether a node reaches itself ($R^{(0)} = I \lor E$) or requires $\ge 1$ edge ($R^{(0)} = E$), and verify consistency with the independent grader.
2. **Using floating-point `np.linalg.matrix_rank` for $\mathbb{Z}_2$:** Real rank $\neq$ GF(2) rank! Example: $\begin{pmatrix}1 & 1\\ 1 & 1\end{pmatrix}$ has rank 1 in both, but $\begin{pmatrix}0 & 1 & 1\\ 1 & 0 & 1\\ 1 & 1 & 0\end{pmatrix}$ has rank 3 over $\mathbb{R}$ (det = 2) and rank **2** over $\mathbb{Z}_2$ (det $\equiv 0 \pmod 2$)!

## 8. Connection to Current Research

Bridges WS01 (exact tensor reasoning) and WS10 (formal verification) and directly solves the 20-bit exhaustive bottleneck documented in `docs/audit_existing_tensor_logic.md`.
