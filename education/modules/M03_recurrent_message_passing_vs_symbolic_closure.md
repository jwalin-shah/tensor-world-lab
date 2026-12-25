# M03 — Recurrent Message Passing vs. Symbolic Closure

**Workstreams:** WS03 (Alternative architectures), WS05 (Reasoning), WS12 (Education)
**Prerequisites:** M01, M02, basic PyTorch autograd

---

## 1. Mathematical Derivation

Consider a shared-weight recurrent Graph Neural Network (GNN) with hidden dimension $H$ and rollout depth $K$:

1. **Initialization:** Each node $v \in \{0, \dots, N-1\}$ starts with $x_v = [\mathbb{I}[v=s], \mathbb{I}[v=t]] \in \mathbb{R}^2$ and $h_v^{(0)} = \tanh(W_{\text{in}} x_v + b_{\text{in}}) \in \mathbb{R}^H$.
2. **Recurrent Message Passing ($k = 1, \dots, K$):**
   $$m_v^{\text{fwd},(k)} = \frac{1}{\max(\text{deg}_{\text{in}}(v), 1)} \sum_{u \to v} W_{\text{fwd}} h_u^{(k-1)}$$
   $$m_v^{\text{rev},(k)} = \frac{1}{\max(\text{deg}_{\text{out}}(v), 1)} \sum_{v \to w} W_{\text{rev}} h_w^{(k-1)}$$
   $$h_v^{(k)} = \text{GRUCell}\Big(\big[m_v^{\text{fwd},(k)} \,\|\, m_v^{\text{rev},(k)}\big],\, h_v^{(k-1)}\Big)$$
3. **Readout:** $\hat{p}(s \rightsquigarrow t) = \sigma\big(\text{MLP}(h_t^{(K)})\big)$.

### Light-Cone Theorem (Why Fixed-$K$ Fails on Deep OOD Chains)

Information from node $s$ can travel at most **1 edge per step** along $m^{\text{fwd}}$ (and from $t$ backward at most 1 edge per step along $m^{\text{rev}}$). Therefore, after $K$ steps, node $t$'s receptive field only sees information from $s$ if $\text{dist}(s, t) \le K$ (or $\le 2K$ if bidirectional cues meet, though readout at $t$ alone still requires $K$ hops for the signal to arrive at $t$!). On an unseen chain of length $L > K$, a fixed-$K$ neural reasoner is **provably information-limited**.

## 2. Intuitive Explanation

A neural GNN learns *approximate* message passing from examples, which lets it handle noisy or continuous features that pure Boolean logic cannot. However, without adaptive halting or deeper test-time recurrence (like TRM / PonderNet / Universal Transformers), its reasoning horizon is bounded by $K$.

## 3. Tensor Shapes and Parameter Counts

For `RecurrentGraphReasoner(hidden_dim=32, num_steps=4)`:
- `input_proj`: $2 \times 32 + 32 = 96$
- `msg_fwd` + `msg_rev`: $2 \times (32 \times 32 + 32) = 2,112$
- `GRUCell(64, 32)`: $3 \times (64 \times 32 + 32 \times 32 + 64) = 9,408$
- `readout`: $(32 \times 32 + 32) + (32 \times 1 + 1) = 1,089$
- **Total:** **12,705 parameters** (~50.8 KB in float32).

## 4. Worked Numerical Example

With $N=6$ nodes and $K=4$ steps:
- On a path of length 3 ($0 \to 1 \to 2 \to 3$), signal from $0$ reaches $3$ at step $k=3 \le 4$: solvable.
- On an OOD chain of length 10 ($0 \to 1 \to \dots \to 10$) with $K=4$, node $10$'s hidden state $h_{10}^{(4)}$ is **mathematically invariant** to whether edge $0 \to 1$ exists or not!

## 5. Minimal Executable Demonstration

```bash
python3 -c "
from twlab.models.recurrent_gnn import RecurrentGraphReasoner
m = RecurrentGraphReasoner(hidden_dim=32, num_steps=4)
print('Parameters:', m.parameter_count())
"
```

## 6. Exercise & Verification

Complete `education/exercises/ex03_neural_reachability.py`, then run:

```bash
pytest education/tests/test_comprehension.py -k ex03
```

## 7. Common Mistakes

1. **Wrong adjacency direction:** Multiplying `adj @ h` aggregates *outgoing* neighbors ($v \to w$), whereas forward reachability along $u \to v$ requires `adj.T @ h`!
2. **Evaluating only on in-distribution graphs:** A model with $K=4$ can score $>95\%$ on 4–7 node Erdős-Rényi graphs while collapsing to near-chance on 12-node chains.
3. **Forgetting to normalize degrees:** Unnormalized sums cause exploding activations on higher-degree OOD graphs.

## 8. Connection to Current Research

Sets up our core experimental comparison (`E01`) between exact Tensor Logic (WS01), recurrent GNNs (WS03), and future adaptive-depth recursive architectures such as TRM/HRM (WS03/WS05).
