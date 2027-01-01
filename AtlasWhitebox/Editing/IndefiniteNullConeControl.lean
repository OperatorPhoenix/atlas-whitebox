import AtlasWhitebox.Editing.SecondOrderPearceNullspaceControl
import AtlasWhitebox.Editing.IndefiniteNullConeControl.SignatureDichotomy
import AtlasWhitebox.Editing.IndefiniteNullConeControl.SylvesterAndLoRAFirewall

/-!
# Indefinite Null-Cone Control

Thin barrel re-exporting both submodules of `AtlasWhitebox.Editing.IndefiniteNullConeControl`
(and preserving transitive export of `SecondOrderPearceNullspaceControl`):
- `SignatureDichotomy`: definite impossibility vs. codimension-`≤ 2` closed-form null-cone steering and target efficiency;
- `SylvesterAndLoRAFirewall`: multi-contrast Sylvester obstruction and firewalled `W_down` LoRA null-cone preservation.
-/
