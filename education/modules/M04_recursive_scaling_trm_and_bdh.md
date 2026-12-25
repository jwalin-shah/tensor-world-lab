# M04 — Test-Time Recursive Scaling, TRM, and BDH Local Plasticity

**Workstreams:** WS03, WS05, WS12
**Prerequisites:** M01, M02, M03

## 1. Mathematical Derivation
- **Fixed-$K$ vs. Adaptive-$K$ Recurrence:** Training a shared-weight recurrent core $h^{(k)} = f_\theta(h^{(k-1)}, x)$ on randomized step budgets $K \sim \text{Uniform}[K_{\min}, K_{\max}]$ encourages $f_\theta$ to become a contractive fixpoint map so test-time rollouts $K_{\text{test}} = N$ stay stable.
- **TRM (Jolicoeur-Martineau 2025):** Iterates latent $z$ and answer $y$ with deep supervision across outer loops:
  $$\mathcal{L}_{\text{deep}} = \sum_{l=1}^{L} w_l \,\ell\big(y^{(l)}, y^*\big)$$
- **BDH-inspired Hebbian Plasticity (Kosowski et al. 2025):** Sparse positive activations $x^{(k)} = \text{ReLU}(\dots)$ update a fast synaptic working-memory matrix $\Sigma^{(k+1)} = \gamma \Sigma^{(k)} + \eta \frac{1}{N} (A^\top x^{(k)})^\top x^{(k+1)}$.

## 2. Exercise & Verification
Complete `education/exercises/ex04_recursive_and_hebbian.py` and run `TWLAB_EDU_TARGET=student pytest education/tests/test_comprehension.py -k ex04`.
