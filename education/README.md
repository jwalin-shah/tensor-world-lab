# Tensor World Lab — Personal ML & Reasoning Curriculum (WS12)

This curriculum runs **concurrently** with the research program. You do not need to finish all modules before experiments run, but every major baseline in `src/twlab/` has a companion module here so you can derive, implement, and challenge it yourself.

## Daily 3-Hour Study Protocol

| Block | Duration | Activity |
| ----- | -------- | -------- |
| 1 | 45 min | Mathematics and theory (derive equations from `modules/` on paper) |
| 2 | 60 min | Implementing algorithms yourself in `exercises/` (without opening `reference/`) |
| 3 | 30 min | Reading primary research papers listed in `registry/sources.yaml` |
| 4 | 30 min | Reviewing agent experiments, manifests, and failure examples |
| 5 | 15 min | Recording findings, open questions, and next hypotheses |

## Module Progression (First Milestone)

1. **[M01: Tensor Contractions, Einstein Summation & Semirings](modules/M01_tensor_contractions_and_einsum.md)**
   - Exercise: `exercises/ex01_einsum_basics.py`
   - Reference: `reference/ref01_einsum_basics.py`
2. **[M02: Exact Relational Deduction, Fixpoints & GF(2) Invariants](modules/M02_exact_relational_deduction_and_fixpoints.md)**
   - Exercise: `exercises/ex02_boolean_closure.py`
   - Reference: `reference/ref02_boolean_closure.py`
3. **[M03: Recurrent Message Passing vs. Symbolic Closure](modules/M03_recurrent_message_passing_vs_symbolic_closure.md)**
   - Exercise: `exercises/ex03_neural_reachability.py`
   - Reference: `reference/ref03_neural_reachability.py`

## Running Comprehension Tests

```bash
# Test your own student implementations (default)
pytest education/tests/test_comprehension.py

# Verify against the separate reference implementations
TWLAB_EDU_TARGET=reference pytest education/tests/test_comprehension.py
```
