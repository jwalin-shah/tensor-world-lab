# M05 — JEPA Latent Prediction and Anti-Collapse Regularization

**Workstreams:** WS06, WS12
**Prerequisites:** M01, M03

## 1. Mathematical Derivation
Instead of reconstructing noisy observations $o_{t+1}$, a Joint-Embedding Predictive Architecture predicts target latents $z_{t+1}^{\text{tg}} = \bar{f}_{\bar{\theta}}(o_{t+1})$ produced by an Exponential Moving Average (EMA) target encoder:
$$\mathcal{L}_{\text{JEPA}} = \big\|g_\phi(f_\theta(o_t), a_t) - \text{sg}(\bar{f}_{\bar{\theta}}(o_{t+1}))\big\|_2^2 + \lambda \mathcal{L}_{\text{VICReg}}(z_t)$$
where $\mathcal{L}_{\text{VICReg}}$ enforces per-dimension variance $\text{std}(z_j) \ge 1$ and decorrelates off-diagonal covariances to prevent trivial constant collapse ($z \equiv 0$).

## 2. Exercise & Verification
Complete `education/exercises/ex05_jepa_anticollapse.py` and run `TWLAB_EDU_TARGET=student pytest education/tests/test_comprehension.py -k ex05`.
