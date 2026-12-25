# M01 — Tensor Contractions, Einstein Summation, and Logical Semirings

**Workstreams:** WS01 (Mathematical foundations), WS12 (Education)
**Prerequisites:** Linear algebra (matrix multiplication, inner/outer products)

---

## 1. Mathematical Derivation

Given two tensors $A \in \mathbb{R}^{I \times J}$ and $B \in \mathbb{R}^{J \times K}$, standard matrix multiplication contracts the shared index $j$:

$$C_{ik} = \sum_{j=1}^{J} A_{ij} B_{jk}$$

In **Einstein summation (`einsum`)** notation, any index appearing on the right-hand side (inputs) but omitted from the left-hand side (output) is summed over. More generally, replacing $(\mathbb{R}, +, \times)$ with a **semiring** $(S, \oplus, \otimes)$ turns the exact same index contraction into different reasoning operations:

| Semiring | $\oplus$ (combine) | $\otimes$ (compose) | Meaning of $C_{ik} = \bigoplus_j A_{ij} \otimes B_{jk}$ |
| -------- | ------------------ | ------------------- | ------------------------------------------------------- |
| Real $(\mathbb{R}, +, \times)$ | $+$ | $\times$ | Count of paths / linear transformation |
| Boolean $(\{0,1\}, \lor, \land)$ | $\lor$ | $\land$ | Existential join: $\exists j:\ A(i,j) \land B(j,k)$ |
| Tropical $(\mathbb{R}\cup\{\infty\}, \min, +)$ | $\min$ | $+$ | Shortest-path distance composition |
| $\mathbb{Z}_2$ / $\mathrm{GF}(2)$ | $\oplus$ (XOR) | $\land$ (AND) | Parity / linear invariant constraints |

## 2. Intuitive Explanation

A neural network layer is a tensor contraction followed by a nonlinearity. A Datalog rule like `Grandparent(x, z) <- Parent(x, y) AND Parent(y, z)` is **also** a tensor contraction (over the Boolean semiring)! Pedro Domingos' *Tensor Logic* unifies both by treating `einsum` + a temperature-controlled step function as a single primitive.

## 3. Tensor Shapes and Parameter Counts

- Input adjacency/relation $A$: shape `(N, N)`, 0 learned parameters.
- Input relation $B$: shape `(N, N)`, 0 learned parameters.
- Contracted output $C$: shape `(N, N)`, compute cost $O(N^3)$ scalar ops.
- Batched bilinear form `bi,ij,bj->b`: shapes `(B, D)`, `(D, D)`, `(B, D)` $\to$ `(B,)`.

## 4. Worked Numerical Example

Let $N = 3$ nodes $\{0, 1, 2\}$ with `Parent` edges $0 \to 1$ and $1 \to 2$:

$$P = \begin{pmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 0 & 0 & 0 \end{pmatrix}$$

Then `Grandparent` $= H(\text{einsum}(\text{"ij,jk->ik"}, P, P))$:

$$(P \cdot P)_{0,2} = P_{0,0}P_{0,2} + P_{0,1}P_{1,2} + P_{0,2}P_{2,2} = 0 + 1 \cdot 1 + 0 = 1$$

All other entries are 0, yielding `Grandparent(0, 2) = 1`.

## 5. Minimal Executable Demonstration

```bash
python3 -c "
import numpy as np
P = np.array([[0,1,0],[0,0,1],[0,0,0]], dtype=np.float32)
GP = (np.einsum('ij,jk->ik', P, P) > 0).astype(np.float32)
print('Grandparent:\n', GP)
"
```

## 6. Exercise & Verification

Complete `education/exercises/ex01_einsum_basics.py` without reading `education/reference/ref01_einsum_basics.py`, then run:

```bash
pytest education/tests/test_comprehension.py -k ex01
```

## 7. Common Mistakes

1. **Forgetting to threshold after real `einsum`:** Real matrix multiplication counts *number of paths*, which grows exponentially with depth and causes overflow if not projected back to $\{0,1\}$ via $H(x) = \mathbb{I}[x > 0]$.
2. **Transposing source and target indices:** `ij,kj->ik` computes $A B^\top$ (shared targets), whereas `ij,jk->ik` computes $A B$ (chaining $i \to j \to k$).
3. **Confusing $\mathbb{Z}_2$ (XOR) with Boolean (OR):** In $\mathbb{Z}_2$, two parallel paths cancel ($1 \oplus 1 = 0$); in Boolean logic, two paths still mean reachable ($1 \lor 1 = 1$).

## 8. Connection to Current Research

Directly underlies `BooleanTensorLogicEngine` in `src/twlab/models/tensor_logic.py` and clarifies the algebraic distinction between `~/projects/tensor-logic` ($\mathbb{Z}_2$) and Domingos' Tensor Logic (Boolean/real/soft-step).
