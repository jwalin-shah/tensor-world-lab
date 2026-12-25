# Audit of Existing `tensor-logic` Repository

**Target Repository:** `/Users/jwalinshah/projects/tensor-logic`
**Audited Commit:** `3a14d45` (`main`, clean working tree)
**Language / Runtime:** Go (`go.mod`, binary `tlogic`)
**License:** MIT (`README.md`)
**Test Status at Audit:** `go test ./...` passes (`internal/extract`, `internal/matcher`, `internal/tensor`, `patterns` in ~0.2s each).

---

## 1. What Was Built

`/Users/jwalinshah/projects/tensor-logic` implements a **$\mathbb{Z}_2$ ($\mathrm{GF}(2)$) linear-subspace invariant prover** designed as a verification gate for the Bridge architecture compiler:

- **`internal/tensor/tensor.go`**: State vectors as `uint64` bitmasks (`Vector`), linear transitions over $\mathbb{Z}_2$ (`Matrix` as `[]uint64`), and invariant subspaces as nullspaces of `ConstraintMatrix` ($I = \ker(C)$).
- **`internal/prover/prover.go`**: `ProveExhaustive(T, I, dim)` checks whether $\forall v \in \ker(C),\ T v \in \ker(C)$ by iterating over all $2^{\text{dim}}$ states (hard-capped at `dim <= 20`).
- **`internal/compose/` & `internal/counter/`**: Parallel composition and counterexample extraction with fix suggestions.
- **`internal/extract/` & `internal/matcher/`**: Natural-language pattern extraction and matching against a 9-pattern catalog (`patterns/patterns.go`, `patterns/daemon_lifecycle.go`).
- **`wayfinder/map.md`**: Documents prototype ladder P1 (done) $\to$ P2 (worktree leasing) $\to$ P3 (composition) $\to$ P4 (Bridge integration) $\to$ P5 (Lean specs).

## 2. Critical Scientific & Engineering Findings

1. **Algebraic Distinction from Domingos' Tensor Logic (2025):**
   - Pedro Domingos' *Tensor Logic* unifies neural networks and symbolic AI via Einstein summation (`einsum`) over real/Boolean/temperature-relaxed tensors (forward/backward chaining, fixpoint relational deduction, and differentiable embeddings).
   - The existing Go repo instead operates strictly over $\mathbb{Z}_2$ (XOR/AND) for linear hardware/protocol invariants. Over $\mathbb{Z}_2$, two parallel paths cancel ($1 \oplus 1 = 0$), so it **cannot** directly express Boolean reachability ($1 \lor 1 = 1$) or differentiable neural reasoning without a separate Boolean/real tensor engine.
2. **Exponential Prover Bottleneck ($O(2^d)$ vs. $O(d^3)$):**
   - `internal/prover/prover.go` enumerates all $2^d$ states and hard-caps at $d = 20$ bits (`wayfinder/map.md` notes composition hits $2^{64}$ states at $8 \times 8$-bit components).
   - **Resolution implemented in `twlab`:** Because $T$ and $C$ are linear over $\mathrm{GF}(2)$, $T(\ker(C)) \subseteq \ker(C)$ holds **if and only if** $C(T b) = 0 \pmod 2$ for every basis vector $b$ of $\ker(C)$. Computing the nullspace basis via Gauss-Jordan elimination over $\mathrm{GF}(2)$ runs in $O(d^3)$ and scales cleanly to 64+ bits (verified in `src/twlab/models/tensor_logic.py::Z2SubspaceProver` and `tests/test_tensor_logic.py`).
3. **Zero Unit Test Coverage on Core Verification Packages:**
   - `go test ./...` reports `[no test files]` for `cmd/tlogic`, `internal/compose`, `internal/counter`, and `internal/prover`.
   - `internal/prover/prover.go` line 73 contains dead code (`parity := dot & 1 // simplified — need popcount; _ = parity`) before calling `checkConstraint`.

## 3. Reuse Strategy

- **Keep `~/projects/tensor-logic`** authoritative for Bridge/Go program-verification integration (P2–P5).
- **Port & upgrade** the $\mathbb{Z}_2$ prover algorithmically ($O(d^3)$ nullspace basis) inside `twlab` (`WS10`) while building the full Boolean & temperature-relaxed Einstein-summation engine (`BooleanTensorLogicEngine`, `SoftTensorLogicEngine`) for `WS01` and `WS05`.
