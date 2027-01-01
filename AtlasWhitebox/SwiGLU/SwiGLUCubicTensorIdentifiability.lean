import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.BalancedSignature
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.CubicTensor
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.ObliqueJennrichRecovery
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.OrthogonalRecovery
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.OvercompleteKhatriRaoRecovery
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.SketchedOvercompleteRecovery

/-!
# SwiGLU Balanced Signatures, Degree-3/5 Tensors, Orthogonal, Oblique & Overcomplete Khatri–Rao Recovery

Barrel re-exporting:
- `BalancedSignature`: `(1+, 1-)` hyperbolic signature of a single non-collinear SwiGLU neuron
  (`|⟨w, u⟩| < ‖w‖ * ‖u‖`, `⟨v, d⟩ ≠ 0`) and `(k+, k-)` orthogonal-subspace signature for `k`
  non-collinear neurons spanning pairwise-orthogonal 2-planes (`horth`); sums of general
  non-orthogonal neurons need not be indefinite (e.g., `H = 3 I ≻ 0`);
- `CubicTensor`: degree-3 odd-part asymmetric cubic form `swigluCubicForm` of bias-free SwiGLU,
  local `t → 0` Taylor extraction through raw and Pre-Norm residual blocks (with `ε > 0`
  scaling `ε^{-3/2}`), and single-neuron `w_g ↔ w_u` swap breaking (`w ≠ 0 ∧ u ≠ 0 ∧ w ≠ u`);
- `ObliqueJennrichRecovery`: two-slice Jennrich matrix-pencil similarity diagonalization
  (`T₁ T₂⁻¹ = A diag(α/β) A⁻¹`) for **obliquely correlated** (`Aᵀ A ≠ I_k`) and **untied**
  (`A ≠ B`) rank-`k` third-order bilinear-cubic slices (`k ≤ d_in`), oblique eigenvector uniqueness
  up to permutation & scale under distinct slice ratios (`GL(k) → S_k × (ℝˣ)^k`), and dual
  biorthogonal rank-1 atom projectors (`P_i² = P_i`, `P_i P_j = 0`, `∑ P_i = 1`, zero sibling leakage);
- `OrthogonalRecovery`: collapse of `O(k)` rotational ambiguity to pure permutations `S_k`
  (or signed permutations under arbitrary nonzero signs) on tied collinear orthonormal neurons
  (`w_i = u_i = e_i`, `Orthonormal ℝ e`, equal nonzero `⟨v, d_i⟩ = λ`), plus explicit `ℝ²`
  witnesses;
- `OvercompleteKhatriRaoRecovery`: Khatri–Rao Gram–Hadamard identity (`(A ⊙ B)ᵀ (A ⊙ B) = (Aᵀ A) ∘ (Bᵀ B)`),
  single-pencil impossibility for `k > d_in`, overcomplete (`k > d_in`, up to `d_in (d_in + 1) / 2`)
  lifted Khatri–Rao Jennrich uniqueness & rank-1 factor sign identification, untied `(B, D)`
  order-3 biorthogonal unmixing, degree-5 odd-part Taylor extraction (`swigluQuinticForm`), and an
  explicit `d = 3, k = 6 > 3` integer witness.

Literature: Sylvester (1852); Khatri & Rao (1968); Harshman / Jennrich (1970); Kruskal (*LAA* 1977);
De Lathauwer (*SIMAX* 2006); Anandkumar et al. (JMLR 2014, `arXiv:1210.7559`); Shazeer (2020,
`arXiv:2002.05202`); Pearce et al. (ICLR 2025, `arXiv:2410.08417`).
-/
