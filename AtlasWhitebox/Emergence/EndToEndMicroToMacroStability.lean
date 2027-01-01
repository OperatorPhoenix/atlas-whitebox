import AtlasWhitebox.Emergence.EndToEndMicroToMacroStability.DepthLDriftBounds
import AtlasWhitebox.Emergence.EndToEndMicroToMacroStability.SoftmaxTVLipschitz
import AtlasWhitebox.Emergence.EndToEndMicroToMacroStability.MasterFourGrainComposition

/-!
# End-to-End Micro-to-Macro Stability: Master 4-Grain Composition Theorem (Weights → Depth-`L` Dobrushin–Hodge Logits → Sharp Softmax TV Lipschitz → `T`-Token Pattern & QIF Leakage)

Thin barrel re-exporting all three submodules of `AtlasWhitebox.Emergence.EndToEndMicroToMacroStability`:
1. `DepthLDriftBounds`: depth-`L` residual stack perturbation recurrences, Dobrushin–Hodge OV
   sensitivity for `MultiLayerTransformerPathAlgebra.stackOut`, firewalled `W_down` LoRA zero
   logit/Pearce drift, and hidden-cancellation vs. co-scaling drift bridges.
2. `SoftmaxTVLipschitz`: finite-vocabulary `ℓ∞` norm/distance, vector oscillation, Scheffé's TV
   identity, calculus-free sharp `TV ≤ tanh(β osc/4) ≤ (β/2) ‖Δz‖_∞` bounds, and `Fin 2` witness.
3. `MasterFourGrainComposition`: `softmaxARPolicy`, trajectory/pattern & QIF stability bounds,
   unified 4-grain composition theorem, and firewalled end-to-end zero-macro-drift corollary.
-/
