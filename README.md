# atlas-whitebox

**Audit trained neural networks from raw weights: token flip radii, four-channel SwiGLU diffs, and zero-ghost adapter merges.**

Activation probes and sparse autoencoders measure a learned proxy, not the weights themselves. That leaves an unmeasured gap between the probe and the network. `atlas-whitebox` recomputes algebraic decompositions from raw weight tensors and checks decision premises in exact rational arithmetic, backed by Lean 4 proofs. If a theorem premise fails, such as unequal class biases or a mismatched margin, the verifier refuses to guess and withholds the bound.

> For API signatures, boundary specs, Lean 4 theorem tables, and extended scripts, see [REFERENCE.md](REFERENCE.md).

---

## Why Net Margins Hide Fragile Tokens

Before final normalization (`RMSNorm`), a transformer sums upstream component writes into its residual stream. Two prompts can share an identical net logit margin while hiding very different levels of internal cancellation:

| Upstream Signed Contrasts | Net Margin ($M$) | Gross Unsigned Mass ($G$) | Exact Flip Radius ($r^\star = M / G$) |
| :--- | :---: | :---: | :---: |
| `[2, -1]` (low opposition) | `1` | `3` | **`1/3`** (`33.3%`) |
| `[10, -9]` (heavy cancellation) | `1` | `19` | **`1/19`** (`5.3%`, `6.3×` easier to flip) |
| `Qwen/Qwen2.5-1.5B` held-out prompts (57 writes) | `5.4–26.1` | `111–245` | **`2.83%–13.25%`** (`0.99 r*` holds, `1.01 r*` flips) |

When class biases are equal, every componentwise relative perturbation below $r^\star = M / G$ keeps the winning token ahead. An explicit adversary just above $r^\star$ flips it. Standard net-margin checks miss this collapse.

Inside gated MLP blocks (`SwiGLU`), the gate and up projections multiply elementwise. That multiplication creates three hazards that linear diagnostics miss:

- Adding two adapters onto shared neurons injects bilinear ghost cross-terms even when their readouts are orthogonal. In a canonical exact witness, `-23/16` in ghost terms wipes out most of the `+17/8` intended signal. Installing adapters on disjoint pruned-and-grafted slots removes ghost cross-terms to zero.
- An opposing pair of `SwiGLU` neurons cancels every odd order and leaves a pure quadratic signal ($z^2$) with zero linear correlation. Linear concept erasure misses that signal unless the protected subspace is removed from both the gate and up-projection kernels before multiplication.
- Rescaling up- and down-projection weights by opposite per-neuron factors leaves both the forward output and the degree-3 `SwiGLU` cubic tensor unchanged. Coordinate-level weight heuristics can mistake equivalent networks for different circuits.

---

## Quickstart

Install the package to run an exact flip-radius check (including refusal on an inconsistent margin) alongside a zero-residual four-channel `SwiGLU` diff:

```bash
pip install atlas-whitebox
```

```python
from fractions import Fraction
import atlas_whitebox as wb

# 1. Exact equal-bias flip radius: [2, -1] -> M=1, G=3 -> r* = 1/3
rad_ok = wb.certify_normalized_readout_flip_radius([2, -1])
rad_bad = wb.certify_normalized_readout_flip_radius([2, -1], margin=6)  # refused

# 2. Exact zero-residual 4-channel SwiGLU weight diff (no hooks or probes)
diff = wb.certify_swiglu_four_channel_diff(
    Wg=[[1, 2], [0, 1]], Wv=[[2, -1], [1, 1]], Wd=[[1, 1], [-1, 2]],
    dWg=[[Fraction(1, 4), 0], [0, Fraction(1, 2)]],
    dWv=[[0, Fraction(1, 2)], [Fraction(-1, 4), 0]],
    dWd=[[Fraction(1, 2), 0], [0, Fraction(-1, 4)]],
    x=[Fraction(3, 2), Fraction(-1, 2)],
)
print("flip_radius:", rad_ok["summary"]["flip_radius_exact"],
      "| bad_margin_withheld:", rad_bad["summary"]["flip_radius_exact"] is None,
      "| diff_verified:", wb.verify_wb_receipt_integrity(diff).holds)
```

Expected output:

```text
flip_radius: 1/3 | bad_margin_withheld: True | diff_verified: True
```

---

## Certified Bounds and Open Pretrained Limits

Under positive normalization variance, positive net margin, and equal class biases, $r^\star = M / G$ is both necessary and sufficient for componentwise relative perturbations. Whenever class biases differ (for example, a nonzero `LayerNorm` bias) or a supplied margin disagrees with the recomputed fan sum, radial homogeneity breaks and the certifier withholds the radius.

Every rational four-channel `SwiGLU` weight diff closes with zero residual, and disjoint slot merges eliminate bilinear cross-terms. All-order nonlinear concept firewalls require projecting out the protected subspace in both gate and up branches. Attention write uniqueness is checked by exact rational rank tests without floating-point SVD thresholds, and downgrades to conditional status when injectivity is assumed. Direct linear KV-cache nullspace edits hold on linear stages and leak across intervening normalization or MLP layers.

Core rational verifiers rest on zero-`sorry` Lean 4 proofs and passed `13/13` local offline verification checks across `6` cached open-weight model families (`9` snapshots). On dense pretrained checkpoints, cubic tensor diagonalization currently achieves partial (`0.44–0.55`) recovery, and wide-radius global bounds across full 30-layer models remain open. Exact theorem anchors and formal boundary IDs are listed in [REFERENCE.md](REFERENCE.md).

---

## Related Packages

The net-versus-gross cancellation ratio ($M / G$) drives both the `21×` fragility collapse of countervailing signed memories in [`relic`](https://github.com/OperatorPhoenix/relic) and catastrophic cancellation in floating-point linear solvers across [`exact-numerics`](https://github.com/OperatorPhoenix/exact-numerics) and [`economic-networks`](https://github.com/OperatorPhoenix/economic-networks). Within the neural verification stack, weight-native `SwiGLU` algebra connects to certified local inference charts in [`algebraic-inference`](https://github.com/OperatorPhoenix/algebraic-inference) and token-level post-training attribution in [`sequence-optim`](https://github.com/OperatorPhoenix/sequence-optim).

- Companion paper `P03` (*Weight-Native Exact Transformer Forensics*) in [`open-library`](https://github.com/OperatorPhoenix/open-library)
- Built on [`verification-kernel`](https://github.com/OperatorPhoenix/verification-kernel)
- Adjacent packages: [`algebraic-inference`](https://github.com/OperatorPhoenix/algebraic-inference), [`sequence-optim`](https://github.com/OperatorPhoenix/sequence-optim), [`exact-numerics`](https://github.com/OperatorPhoenix/exact-numerics)
- Technical reference & license: [REFERENCE.md](REFERENCE.md), MITNC-1.1 (`LicenseRef-MITNC-1.1`) ([LICENSE](LICENSE), [CITATION.cff](CITATION.cff))
