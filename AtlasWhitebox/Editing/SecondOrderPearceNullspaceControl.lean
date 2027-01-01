import AtlasWhitebox.Editing.SecondOrderPearceNullspaceControl.JointNullspaceControl
import AtlasWhitebox.Editing.SecondOrderPearceNullspaceControl.TruncatedSpectralResidual
import AtlasWhitebox.Editing.SecondOrderPearceNullspaceControl.MultiStepRollout

/-!
# Second-Order Pearce Nullspace Control

Thin barrel re-exporting all three submodules of `AtlasWhitebox.Editing.SecondOrderPearceNullspaceControl`:
- `JointNullspaceControl`: joint first+second-order safe steering subspace and LoRA firewall invariance;
- `TruncatedSpectralResidual`: top-`r` spectral-projection residual law and monotone collateral ceilings;
- `MultiStepRollout`: transient basin snap-back vs. persistent lock-in with `(1 - ρ)⁻¹` amplification.
-/
