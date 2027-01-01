import Mathlib
import VerificationKernel.Mechanics.Descent.FiniteCechLiteralEffectivity
import VerificationKernel.Kernel.Decisions.EditGauge

/-!
# Wing 2 Descent Inhabitant: Finite Gauge-Frame Covers & Gated-MLP Čech Effectivity

Machine-checked, `0 sorry` general-law inhabitant of **Wing 2 of `VerificationKernel.Mechanics`
(`VerificationKernel.Mechanics.Descent`)**, bridging `FiniteCechLiteralEffectivity` directly to
`VerificationKernel.Kernel.Decisions.EditGauge`:

1. **Action Groupoid & Framed Gauge Cover (`ActionGroupoid`, `GaugeFrameGroupoid`,
   `gaugeFrameCover`, `gaugeFrameEffectiveCover`):**
   For ANY finite group `G` acting on ANY finite configuration carrier `X` (without assuming
   freeness, transitivity, or a basepoint in `X`), the forgetful framing functor
   `gaugeFrameCover G X : GaugeFrameGroupoid G X ⥤ ActionGroupoid G X` (`(g, x) ↦ x`,
   morphism `↦ g₂ * g₁⁻¹`) satisfies `VerificationKernel.Mechanics.Descent.SelectedFiniteEffectiveCover`:
   object surjectivity via `(1, x)` and unique outgoing/incoming lifts via `(h * g₁, y)` and
   `(h⁻¹ * g₂, x)`.
2. **Concrete Čech Overlap Characterization (`cechDegree1_equiv`, `overlapTransition`,
   `diagonal_transition_one`, `tripleOverlap_cocycle`, `overlapTransition_conjugation`):**
   Identifies `ConcreteCechDegree (gaugeFrameCover G X) 1` explicitly with `X × G × G`,
   exhibiting the exact overlap transition `g₁ * g₀⁻¹`, diagonal unit `1`, triple-overlap
   cocycle `(g₂ * g₁⁻¹) * (g₁ * g₀⁻¹) = g₂ * g₀⁻¹`, and conjugation under base gauge arrows.
3. **Gauge-Equivariant `NormalizedGroupoidTransport` & Literal Finite Čech Descent
   (`equivariantTransport`, `cartesianSection_equiv_equivariantMap`,
   `gaugeEquivariant_cartesianSections_equiv_descent`):**
   Builds a genuine contravariant `NormalizedGroupoidTransport (ActionGroupoid G X)` for any
   `G`-acted local certificate/readout fiber `Y`, proves that `CartesianSectionGroupoid` is in
   exact bijection with `G`-equivariant maps `X → Y` (specializing to `G`-invariant exact reads
   under the trivial action), and invokes `VerificationKernel.Mechanics.Descent.cartesianSections_equiv_descent`
   to obtain the canonical equivalence between global `G`-equivariant sections and literal finite
   Čech descent data.
4. **Concrete Neural / `EditGauge` Instantiations (`SignFlipGauge`, `PermGauge`, `GatedMLP`):**
   Instantiates the entire Wing 2 descent equivalence to BOTH finite discrete gauge groups of
   an `m`-neuron gated MLP / SwiGLU (`VerificationKernel.Mechanics.Recovered.EditGauge.mlp_gauge_invariant`
   and `Fintype.sum_equiv`):
   - **Sign-flip gauge group** `SignFlipGauge m := Fin m → ℤˣ` (`2^m` elements),
   - **Neuron-permutation gauge group** `PermGauge m := Equiv.Perm (Fin m)` (`m!` elements),
   supplying BOTH gauge-invariant functional-write sections (`mlpEval act : U → D`) AND
   genuinely non-trivial equivariant per-neuron edit fields (`EditField m D := Fin m → D`),
   plus explicit inhabited descent objects on the canonical gauge orbit of any `GatedMLP`.
-/

noncomputable section

open CategoryTheory CategoryTheory.Category
open VerificationKernel.Mechanics.Descent
open VerificationKernel.Mechanics.Recovered

namespace AtlasWhitebox.Descent.DescentGaugeInhabitant

set_option autoImplicit false

/-! ## 1. Finite Action Groupoid and Framed Gauge Cover -/

section ActionAndFrame

universe u

/-- Dedicated base action groupoid for a group `G` acting on a configuration carrier `X`.
Using a dedicated wrapper avoids competing `Category` instances on `X` or `ActionCategory`. -/
structure ActionGroupoid (G X : Type u) where
  point : X

namespace ActionGroupoid

variable {G X : Type u} [Group G] [MulAction G X]

/-- A morphism `x ⟶ y` in `ActionGroupoid G X` is a group element `act : G` moving `x` to `y`. -/
structure Hom (x y : ActionGroupoid G X) : Type u where
  act : G
  eq : act • x.point = y.point

@[ext]
theorem Hom.ext {x y : ActionGroupoid G X} {f g : Hom x y} (h : f.act = g.act) : f = g := by
  cases f; cases g; simp only at h; subst h; rfl

/-- Identity arrow in `ActionGroupoid G X`. -/
def id (x : ActionGroupoid G X) : Hom x x where
  act := 1
  eq := one_smul G x.point

/-- Composition of action arrows: `(f ≫ g).act = g.act * f.act`. -/
def comp {x y z : ActionGroupoid G X} (f : Hom x y) (g : Hom y z) : Hom x z where
  act := g.act * f.act
  eq := by rw [mul_smul, f.eq, g.eq]

instance category : Category.{u} (ActionGroupoid G X) where
  Hom := Hom
  id := id
  comp := comp
  id_comp _ := Hom.ext (mul_one _)
  comp_id _ := Hom.ext (one_mul _)
  assoc _ _ _ := Hom.ext (mul_assoc _ _ _).symm

/-- Inverse of an action arrow. -/
def inv {x y : ActionGroupoid G X} (f : x ⟶ y) : y ⟶ x where
  act := f.act⁻¹
  eq := inv_smul_eq_iff.mpr f.eq.symm

instance groupoid : Groupoid.{u} (ActionGroupoid G X) where
  inv := inv
  inv_comp f := Hom.ext (mul_inv_cancel f.act)
  comp_inv f := Hom.ext (inv_mul_cancel f.act)

@[simp] theorem id_act (x : ActionGroupoid G X) : (𝟙 x : x ⟶ x).act = 1 := rfl

@[simp] theorem comp_act {x y z : ActionGroupoid G X} (f : x ⟶ y) (g : y ⟶ z) :
    (f ≫ g).act = g.act * f.act := rfl

@[simp] theorem inv_act {x y : ActionGroupoid G X} (f : x ⟶ y) :
    (Groupoid.inv f).act = f.act⁻¹ := rfl

theorem eqToHom_act {x y : ActionGroupoid G X} (h : x = y) :
    (eqToHom h : x ⟶ y).act = 1 := by
  subst y
  rfl

end ActionGroupoid

/-- Framed gauge cover groupoid `GaugeFrameGroupoid G X`: objects are framed configurations
`(frame, point) : G × X`, and a unique morphism `(g₁, x₁) ⟶ (g₂, x₂)` exists precisely when
the frame transition `g₂ * g₁⁻¹` carries `x₁` to `x₂`. -/
structure GaugeFrameGroupoid (G X : Type u) where
  frame : G
  point : X

@[ext]
theorem GaugeFrameGroupoid.ext {G X : Type u} {u v : GaugeFrameGroupoid G X}
    (hf : u.frame = v.frame) (hp : u.point = v.point) : u = v := by
  cases u; cases v; simp only at hf hp; subst hf; subst hp; rfl

namespace GaugeFrameGroupoid

variable {G X : Type u} [Group G] [MulAction G X]

/-- Unique-when-inhabited morphism between framed configurations in universe `u`. -/
structure Hom (u v : GaugeFrameGroupoid G X) : Type u where
  eq : (v.frame * u.frame⁻¹) • u.point = v.point

instance homSubsingleton (u v : GaugeFrameGroupoid G X) : Subsingleton (Hom u v) where
  allEq a b := by cases a; cases b; rfl

instance category : Category.{u} (GaugeFrameGroupoid G X) where
  Hom := Hom
  id u := ⟨by rw [mul_inv_cancel, one_smul]⟩
  comp {u v w} f g :=
    ⟨by
      have hmul : w.frame * u.frame⁻¹ = (w.frame * v.frame⁻¹) * (v.frame * u.frame⁻¹) := by
        group
      rw [hmul, mul_smul, f.eq, g.eq]⟩
  id_comp _ := Subsingleton.elim _ _
  comp_id _ := Subsingleton.elim _ _
  assoc _ _ _ := Subsingleton.elim _ _

theorem hom_eq {u v : GaugeFrameGroupoid G X} (a b : u ⟶ v) : a = b :=
  Subsingleton.elim (α := Hom u v) a b

instance groupoid : Groupoid.{u} (GaugeFrameGroupoid G X) where
  inv {u v} f :=
    ⟨by
      have hinv : u.frame * v.frame⁻¹ = (v.frame * u.frame⁻¹)⁻¹ := by group
      rw [hinv, inv_smul_eq_iff]
      exact f.eq.symm⟩
  inv_comp _ := hom_eq _ _
  comp_inv _ := hom_eq _ _

end GaugeFrameGroupoid

variable (G X : Type u) [Group G] [MulAction G X]

/-- Forgetful framing cover functor `GaugeFrameGroupoid G X ⥤ ActionGroupoid G X`:
forgets the gauge frame `(g, x) ↦ x` and reads the transition ratio `g₂ * g₁⁻¹` on morphisms. -/
def gaugeFrameCover : GaugeFrameGroupoid G X ⥤ ActionGroupoid G X where
  obj u := ⟨u.point⟩
  map {u v} f := ⟨v.frame * u.frame⁻¹, f.eq⟩
  map_id u := ActionGroupoid.Hom.ext (mul_inv_cancel u.frame)
  map_comp {u v w} f g := ActionGroupoid.Hom.ext (by
    show w.frame * u.frame⁻¹ = (w.frame * v.frame⁻¹) * (v.frame * u.frame⁻¹)
    group)

@[simp] theorem gaugeFrameCover_obj (u : GaugeFrameGroupoid G X) :
    (gaugeFrameCover G X).obj u = ⟨u.point⟩ := rfl

@[simp] theorem gaugeFrameCover_map {u v : GaugeFrameGroupoid G X} (f : u ⟶ v) :
    ((gaugeFrameCover G X).map f).act = v.frame * u.frame⁻¹ := rfl

/-- Canonical outgoing lift along `gaugeFrameCover G X`: shifts the frame by `f.act`. -/
def gaugeOutgoingLift (u : GaugeFrameGroupoid G X) (b : ActionGroupoid G X)
    (f : (gaugeFrameCover G X).obj u ⟶ b) :
    OutgoingLift (gaugeFrameCover G X) f where
  target := ⟨f.act * u.frame, b.point⟩
  target_eq := rfl
  hom := ⟨by
    have hmul : (f.act * u.frame) * u.frame⁻¹ = f.act := by group
    rw [hmul]
    exact f.eq⟩
  map_hom := by
    apply ActionGroupoid.Hom.ext
    rw [ActionGroupoid.comp_act, ActionGroupoid.eqToHom_act, one_mul, gaugeFrameCover_map]
    group

/-- Uniqueness of outgoing lifts for `gaugeFrameCover G X`. -/
theorem gaugeOutgoingLift_unique (u : GaugeFrameGroupoid G X) (b : ActionGroupoid G X)
    (f : (gaugeFrameCover G X).obj u ⟶ b)
    (lift : OutgoingLift (gaugeFrameCover G X) f) :
    lift = gaugeOutgoingLift G X u b f := by
  have hpoint : lift.target.point = b.point :=
    congrArg ActionGroupoid.point lift.target_eq
  have hact : lift.target.frame * u.frame⁻¹ = f.act := by
    have hm := congrArg ActionGroupoid.Hom.act lift.map_hom
    rw [ActionGroupoid.comp_act, ActionGroupoid.eqToHom_act, one_mul, gaugeFrameCover_map] at hm
    exact hm
  have hframe : lift.target.frame = f.act * u.frame :=
    eq_mul_of_mul_inv_eq hact
  have htarget : lift.target = ⟨f.act * u.frame, b.point⟩ := by
    cases lt_eq : lift.target with
    | mk fr pt =>
      rw [lt_eq] at hpoint hframe
      dsimp only at hpoint hframe
      subst hpoint; subst hframe; rfl
  cases lift with
  | mk lt lte lhom lmh =>
    dsimp at htarget
    subst htarget
    have hhom : lhom = (gaugeOutgoingLift G X u b f).hom := GaugeFrameGroupoid.hom_eq _ _
    subst hhom
    rfl

/-- Canonical incoming lift along `gaugeFrameCover G X`: shifts the frame by `f.act⁻¹`. -/
def gaugeIncomingLift (u : GaugeFrameGroupoid G X) (b : ActionGroupoid G X)
    (f : b ⟶ (gaugeFrameCover G X).obj u) :
    IncomingLift (gaugeFrameCover G X) f where
  source := ⟨f.act⁻¹ * u.frame, b.point⟩
  source_eq := rfl
  hom := ⟨by
    have hmul : u.frame * (f.act⁻¹ * u.frame)⁻¹ = f.act := by group
    rw [hmul]
    exact f.eq⟩
  map_hom := by
    apply ActionGroupoid.Hom.ext
    rw [ActionGroupoid.comp_act, ActionGroupoid.eqToHom_act, mul_one, gaugeFrameCover_map]
    group

/-- Uniqueness of incoming lifts for `gaugeFrameCover G X`. -/
theorem gaugeIncomingLift_unique (u : GaugeFrameGroupoid G X) (b : ActionGroupoid G X)
    (f : b ⟶ (gaugeFrameCover G X).obj u)
    (lift : IncomingLift (gaugeFrameCover G X) f) :
    lift = gaugeIncomingLift G X u b f := by
  have hpoint : lift.source.point = b.point :=
    congrArg ActionGroupoid.point lift.source_eq
  have hact : u.frame * lift.source.frame⁻¹ = f.act := by
    have hm := congrArg ActionGroupoid.Hom.act lift.map_hom
    rw [ActionGroupoid.comp_act, ActionGroupoid.eqToHom_act, mul_one, gaugeFrameCover_map] at hm
    exact hm.symm
  have hframe : lift.source.frame = f.act⁻¹ * u.frame := by
    have h1 : f.act * lift.source.frame = u.frame := by
      calc
        f.act * lift.source.frame = (u.frame * lift.source.frame⁻¹) * lift.source.frame := by
          rw [hact]
        _ = u.frame := by group
    exact eq_inv_mul_of_mul_eq h1
  have hsource : lift.source = ⟨f.act⁻¹ * u.frame, b.point⟩ := by
    cases ls_eq : lift.source with
    | mk fr pt =>
      rw [ls_eq] at hpoint hframe
      dsimp only at hpoint hframe
      subst hpoint; subst hframe; rfl
  cases lift with
  | mk ls lse lhom lmh =>
    dsimp at hsource
    subst hsource
    have hhom : lhom = (gaugeIncomingLift G X u b f).hom := GaugeFrameGroupoid.hom_eq _ _
    subst hhom
    rfl

/-- **Selected Finite Effective Cover over `ActionGroupoid G X`:**
For ANY finite group `G` acting on ANY finite configuration carrier `X`, the framed gauge cover
`gaugeFrameCover G X : GaugeFrameGroupoid G X ⥤ ActionGroupoid G X` is a genuine
`VerificationKernel.Mechanics.Descent.SelectedFiniteEffectiveCover`. -/
def gaugeFrameEffectiveCover [Fintype G] [Fintype X] :
    SelectedFiniteEffectiveCover (gaugeFrameCover G X) where
  sourceObjectFintype :=
    Fintype.ofEquiv (G × X)
      { toFun := fun p => ⟨p.1, p.2⟩
        invFun := fun u => (u.frame, u.point)
        left_inv := fun _ => rfl
        right_inv := fun _ => rfl }
  targetObjectFintype :=
    Fintype.ofEquiv X
      { toFun := fun x => ⟨x⟩
        invFun := fun b => b.point
        left_inv := fun _ => rfl
        right_inv := fun _ => rfl }
  sourceHomFintype u v := by
    classical
    letI : Fintype (PLift ((v.frame * u.frame⁻¹) • u.point = v.point)) := inferInstance
    exact Fintype.ofEquiv (PLift ((v.frame * u.frame⁻¹) • u.point = v.point))
      { toFun := fun h => ⟨h.down⟩
        invFun := fun f => ⟨f.eq⟩
        left_inv := fun _ => rfl
        right_inv := fun _ => rfl }
  targetHomFintype x y := by
    classical
    exact Fintype.ofEquiv { g : G // g • x.point = y.point }
      { toFun := fun p => ⟨p.1, p.2⟩
        invFun := fun f => ⟨f.act, f.eq⟩
        left_inv := fun _ => rfl
        right_inv := fun _ => rfl }
  objectSurjective b := ⟨⟨1, b.point⟩, rfl⟩
  outgoingLift u b f :=
    { default := gaugeOutgoingLift G X u b f
      uniq := gaugeOutgoingLift_unique G X u b f }
  incomingLift u b f :=
    { default := gaugeIncomingLift G X u b f
      uniq := gaugeIncomingLift_unique G X u b f }

/-! ## 2. Explicit Characterization of Concrete Čech Degrees 1 & 2 -/

/-- Exact equivalence between concrete Čech degree-1 pair overlaps over `gaugeFrameCover G X`
and triples `(x, (g₀, g₁)) : X × G × G` (base configuration plus two gauge frames). -/
def cechDegree1_equiv :
    ConcreteCechDegree (gaugeFrameCover G X) 1 ≃ X × G × G where
  toFun P := (P.base.point, (P.coordinate 0).frame, (P.coordinate 1).frame)
  invFun t :=
    { base := ⟨t.1⟩
      coordinate := fun i => if i = 0 then ⟨t.2.1, t.1⟩ else ⟨t.2.2, t.1⟩
      coordinate_eq := fun i => by fin_cases i <;> rfl }
  left_inv P := by
    cases P with
    | mk base coord ceq =>
      cases base with
      | mk pt =>
        have hcoord :
            (fun i : Fin 2 =>
              if i = 0 then (⟨(coord 0).frame, pt⟩ : GaugeFrameGroupoid G X)
              else ⟨(coord 1).frame, pt⟩) = coord := by
          funext i
          match i with
          | ⟨0, _⟩ =>
            exact GaugeFrameGroupoid.ext rfl (congrArg ActionGroupoid.point (ceq 0)).symm
          | ⟨1, _⟩ =>
            exact GaugeFrameGroupoid.ext rfl (congrArg ActionGroupoid.point (ceq 1)).symm
        dsimp only
        congr 1
  right_inv t := rfl

/-- The gauge transition element `g₁ * g₀⁻¹ : G` attached to a concrete Čech degree-1 overlap. -/
def overlapTransition (P : ConcreteCechDegree (gaugeFrameCover G X) 1) : G :=
  (P.coordinate 1).frame * (P.coordinate 0).frame⁻¹

/-- A diagonal pair overlap (`coordinate 0 = coordinate 1`) has trivial transition `1`. -/
theorem diagonal_transition_one (P : ConcreteCechDegree (gaugeFrameCover G X) 1)
    (hdiag : P.coordinate 0 = P.coordinate 1) :
    overlapTransition G X P = 1 := by
  unfold overlapTransition
  rw [hdiag, mul_inv_cancel]

/-- **Exact Čech 1-Cocycle Law on Degree-2 Triple Overlaps:**
For every triple overlap `T : ConcreteCechDegree (gaugeFrameCover G X) 2` with frames `g₀, g₁, g₂`,
the pairwise transitions satisfy `(g₂ * g₁⁻¹) * (g₁ * g₀⁻¹) = g₂ * g₀⁻¹`. -/
theorem tripleOverlap_cocycle (T : ConcreteCechDegree (gaugeFrameCover G X) 2) :
    ((T.coordinate 2).frame * (T.coordinate 1).frame⁻¹) *
      ((T.coordinate 1).frame * (T.coordinate 0).frame⁻¹) =
      (T.coordinate 2).frame * (T.coordinate 0).frame⁻¹ := by
  group

/-- **Conjugation Law for Overlap Transitions under Morphisms of Degree-1 Overlaps:**
Every morphism `α : P ⟶ Q` in `ConcreteCechDegree (gaugeFrameCover G X) 1` conjugates the
overlap transition by the base action arrow `α.base.act`. -/
theorem overlapTransition_conjugation
    {P Q : ConcreteCechDegree (gaugeFrameCover G X) 1} (α : P ⟶ Q) :
    overlapTransition G X Q =
      α.base.act * overlapTransition G X P * α.base.act⁻¹ := by
  have hcoord : ∀ i : Fin 2, (Q.coordinate i).frame = α.base.act * (P.coordinate i).frame := by
    intro i
    have hc := congrArg ActionGroupoid.Hom.act (α.commutes i)
    rw [ActionGroupoid.comp_act, ActionGroupoid.comp_act, ActionGroupoid.eqToHom_act,
      ActionGroupoid.eqToHom_act, one_mul, mul_one, gaugeFrameCover_map] at hc
    exact eq_mul_of_mul_inv_eq hc
  unfold overlapTransition
  rw [hcoord 0, hcoord 1]
  group

end ActionAndFrame

/-! ## 3. Gauge-Equivariant `NormalizedGroupoidTransport` & Literal Finite Čech Descent -/

section EquivariantTransport

universe u uF

variable (G X : Type u) [Group G] [MulAction G X]
variable (Y : Type uF) [MulAction G Y]

private theorem discrete_hom_eq {Y : Type uF} {a b : Discrete Y} (f g : a ⟶ b) : f = g :=
  Subsingleton.elim (α := ULift (PLift (a.as = b.as))) f g

/-- Contravariant arrow reindexing on `Cat.of (Discrete Y)` induced by `f : x ⟶ y` in
`(ActionGroupoid G X)ᵒᵖ`: acts on `z : Y` by pullback `f.unop.act⁻¹ • z`. -/
def equivariantMap {x y : (ActionGroupoid G X)ᵒᵖ} (f : x ⟶ y) :
    Cat.of (Discrete Y) ⟶ Cat.of (Discrete Y) :=
  Functor.toCatHom (Discrete.functor (fun z : Y => Discrete.mk (f.unop.act⁻¹ • z)))

theorem equivariantMap_id (x : (ActionGroupoid G X)ᵒᵖ) :
    equivariantMap G X Y (𝟙 x) = 𝟙 (Cat.of (Discrete Y)) := by
  apply Cat.Hom.ext
  refine CategoryTheory.Functor.ext (fun z => ?_) (fun _ _ _ => discrete_hom_eq _ _)
  change Discrete.mk ((𝟙 x.unop : x.unop ⟶ x.unop).act⁻¹ • z.as) = z
  rw [ActionGroupoid.id_act, inv_one, one_smul]
  rfl

theorem equivariantMap_comp {x y z : (ActionGroupoid G X)ᵒᵖ} (f : x ⟶ y) (g : y ⟶ z) :
    equivariantMap G X Y (f ≫ g) = equivariantMap G X Y f ≫ equivariantMap G X Y g := by
  apply Cat.Hom.ext
  refine CategoryTheory.Functor.ext (fun a => ?_) (fun _ _ _ => discrete_hom_eq _ _)
  change Discrete.mk ((g.unop ≫ f.unop : z.unop ⟶ x.unop).act⁻¹ • a.as) =
    Discrete.mk (g.unop.act⁻¹ • (f.unop.act⁻¹ • a.as))
  rw [ActionGroupoid.comp_act, mul_inv_rev, mul_smul]

private theorem discreteCat_hom2_eq {C : Type uF} [Category.{uF} C]
    {F₁ F₂ : Cat.of C ⟶ Cat.of (Discrete Y)} (α β : F₁ ⟶ F₂) : α = β := by
  apply Cat.Hom₂.ext
  apply NatTrans.ext
  funext c
  exact discrete_hom_eq _ _

/-- **Authored `NormalizedGroupoidTransport` for `G`-Equivariant Local Readouts/Certificates:**
Every fiber is the discrete groupoid `Discrete Y`, and transport along `f : x ⟶ y` acts by
contravariant gauge pullback `z ↦ f.act⁻¹ • z`. -/
def equivariantTransport :
    NormalizedGroupoidTransport.{u, u, uF, uF} (ActionGroupoid G X) where
  pseudofunctor :=
    LocallyDiscrete.mkPseudofunctor
      (fun _ : (ActionGroupoid G X)ᵒᵖ => Cat.of (Discrete Y))
      (fun {x y} f => equivariantMap G X Y f)
      (fun x => eqToIso (equivariantMap_id G X Y x))
      (fun {x y z} f g => eqToIso (equivariantMap_comp G X Y f g))
      (fun _ _ _ => discreteCat_hom2_eq Y _ _)
      (fun _ => discreteCat_hom2_eq Y _ _)
      (fun _ => discreteCat_hom2_eq Y _ _)
  fiberIsGroupoid _ := by
    change IsGroupoid (Discrete Y)
    infer_instance

/-- Extract the underlying map `X → Y` from a global cartesian section of `equivariantTransport`. -/
def cartesianSectionMap (σ : CartesianSectionGroupoid (equivariantTransport G X Y)) (x : X) : Y :=
  (σ.obj ⟨x⟩).as

/-- Every global cartesian section of `equivariantTransport G X Y` is an exact `G`-equivariant map
`s (g • x) = g • s x`. -/
theorem cartesianSection_equivariant
    (σ : CartesianSectionGroupoid (equivariantTransport G X Y)) (g : G) (x : X) :
    cartesianSectionMap G X Y σ (g • x) = g • cartesianSectionMap G X Y σ x := by
  let f : (⟨x⟩ : ActionGroupoid G X) ⟶ ⟨g • x⟩ := ⟨g, rfl⟩
  have hcomp := σ.comparison f
  have heq : g⁻¹ • (σ.obj ⟨g • x⟩).as = (σ.obj ⟨x⟩).as :=
    Discrete.eq_of_hom hcomp.hom
  exact inv_smul_eq_iff.mp heq

/-- Construct a global cartesian section of `equivariantTransport G X Y` from ANY `G`-equivariant
map `s : X → Y`. -/
def equivariantToCartesianSection (s : X → Y) (heq : ∀ g : G, ∀ x : X, s (g • x) = g • s x) :
    CartesianSectionGroupoid (equivariantTransport G X Y) where
  obj b := Discrete.mk (s b.point)
  comparison {a b} f :=
    Discrete.eqToIso (by
      show f.act⁻¹ • s b.point = s a.point
      rw [← f.eq, heq f.act a.point, inv_smul_smul])
  identity _ := discrete_hom_eq _ _
  composition _ _ := discrete_hom_eq _ _

/-- **Exact Bijection Between Global Cartesian Sections and `G`-Equivariant Maps:**
The objects of `CartesianSectionGroupoid (equivariantTransport G X Y)` are in canonical bijection
with `G`-equivariant maps `{s : X → Y // ∀ g x, s (g • x) = g • s x}`. -/
def cartesianSection_equiv_equivariantMap :
    CartesianSectionGroupoid (equivariantTransport G X Y) ≃
      { s : X → Y // ∀ g : G, ∀ x : X, s (g • x) = g • s x } where
  toFun σ := ⟨cartesianSectionMap G X Y σ, cartesianSection_equivariant G X Y σ⟩
  invFun p := equivariantToCartesianSection G X Y p.1 p.2
  left_inv σ := by
    cases σ with
    | mk obj comp hid hcomp =>
      change (⟨fun b => Discrete.mk (obj b).as, _, _, _⟩ :
        CartesianSectionGroupoid (equivariantTransport G X Y)) =
        ⟨obj, comp, hid, hcomp⟩
      congr 1
      funext a b f
      exact Iso.ext (discrete_hom_eq _ _)
  right_inv p := by
    cases p
    rfl

/-- **Wing 2 Literal Finite Čech Effectivity for Any Finite Gauge Action:**
Global `G`-equivariant cartesian sections over `ActionGroupoid G X` are canonically equivalent
to literal finite Čech descent data over `GaugeFrameGroupoid G X`, via
`VerificationKernel.Mechanics.Descent.cartesianSections_equiv_descent`. -/
def gaugeEquivariant_cartesianSections_equiv_descent [Fintype G] [Fintype X] :
    CartesianSectionGroupoid (equivariantTransport G X Y) ≌
      CechDescentGroupoid
        (canonicalCechSectionRestrictionData
          (gaugeFrameEffectiveCover G X)
          (equivariantTransport G X Y)) :=
  VerificationKernel.Mechanics.Descent.cartesianSections_equiv_descent
    (gaugeFrameEffectiveCover G X)
    (equivariantTransport G X Y)

end EquivariantTransport

section InvariantTransport

universe u uF

variable (G X : Type u) [Group G] [MulAction G X] (Y : Type uF)

/-- Explicit trivial-action wrapper for gauge-invariant exact-read outputs (`g • y = y`). -/
structure InvariantFiber (Y : Type uF) : Type uF where
  val : Y

instance invariantMulAction (G : Type u) [Group G] (Y : Type uF) :
    MulAction G (InvariantFiber Y) where
  smul _ y := y
  one_smul _ := rfl
  mul_smul _ _ _ := rfl

/-- Specialized transport for gauge-invariant exact reads over `ActionGroupoid G X`. -/
abbrev invariantTransport (G X : Type u) [Group G] [MulAction G X] (Y : Type uF) :
    NormalizedGroupoidTransport.{u, u, uF, uF} (ActionGroupoid G X) :=
  equivariantTransport G X (InvariantFiber Y)

/-- Construct a global cartesian section of `invariantTransport` from any `G`-invariant map
`s : X → Y` (`∀ g x, s (g • x) = s x`). -/
def invariantToCartesianSection (s : X → Y) (hinv : ∀ g : G, ∀ x : X, s (g • x) = s x) :
    CartesianSectionGroupoid (invariantTransport G X Y) :=
  equivariantToCartesianSection G X (InvariantFiber Y) (fun x => ⟨s x⟩)
    (fun g x => congrArg InvariantFiber.mk (hinv g x))

/-- Every global cartesian section of `invariantTransport` is an exact `G`-invariant readout. -/
theorem invariantSection_is_invariant
    (σ : CartesianSectionGroupoid (invariantTransport G X Y)) (g : G) (x : X) :
    (cartesianSectionMap G X (InvariantFiber Y) σ (g • x)).val =
      (cartesianSectionMap G X (InvariantFiber Y) σ x).val :=
  congrArg InvariantFiber.val (cartesianSection_equivariant G X (InvariantFiber Y) σ g x)

/-- Literal finite Čech descent equivalence for gauge-invariant exact-read sections. -/
def gaugeInvariant_cartesianSections_equiv_descent [Fintype G] [Fintype X] :
    CartesianSectionGroupoid (invariantTransport G X Y) ≌
      CechDescentGroupoid
        (canonicalCechSectionRestrictionData
          (gaugeFrameEffectiveCover G X)
          (invariantTransport G X Y)) :=
  gaugeEquivariant_cartesianSections_equiv_descent G X (InvariantFiber Y)

end InvariantTransport

/-! ## 4. Concrete Gated-MLP / SwiGLU Instantiations (`VerificationKernel.Kernel.Decisions.EditGauge`) -/

section EditGaugeInstantiation

/-- An `m`-neuron gated MLP layer `(w, u, d)` over arbitrary real inner-product / normed spaces. -/
structure GatedMLP (m : ℕ) (U D : Type*) where
  w : Fin m → U
  u : Fin m → U
  d : Fin m → D

@[ext]
theorem GatedMLP.ext {m : ℕ} {U D : Type*} {M₁ M₂ : GatedMLP m U D}
    (hw : M₁.w = M₂.w) (hu : M₁.u = M₂.u) (hd : M₁.d = M₂.d) : M₁ = M₂ := by
  cases M₁; cases M₂; simp only at hw hu hd; subst hw; subst hu; subst hd; rfl

/-- Functional write of a gated MLP at input `x` with activation `act` (e.g. `EditGauge.silu`
for SwiGLU), directly reusing `VerificationKernel.Mechanics.Recovered.EditGauge.gluWrite`. -/
def mlpEval {m : ℕ} {U D : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
    [NormedAddCommGroup D] [NormedSpace ℝ D]
    (act : ℝ → ℝ) (M : GatedMLP m U D) (x : U) : D :=
  ∑ j : Fin m, EditGauge.gluWrite act (M.w j) (M.u j) (M.d j) x

/-- SwiGLU specialization (`act = EditGauge.silu`). -/
def swigluEval {m : ℕ} {U D : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
    [NormedAddCommGroup D] [NormedSpace ℝ D]
    (M : GatedMLP m U D) (x : U) : D :=
  mlpEval EditGauge.silu M x

/-- Per-neuron write-direction edit field `Δd : Fin m → D` (dedicated wrapper for nontrivial
gauge-equivariant fiber actions, avoiding competing `Pi.smul'` instances). -/
structure EditField (m : ℕ) (D : Type*) where
  vec : Fin m → D

@[ext]
theorem EditField.ext {m : ℕ} {D : Type*} {e₁ e₂ : EditField m D} (h : e₁.vec = e₂.vec) :
    e₁ = e₂ := by
  cases e₁; cases e₂; simp only at h; subst h; rfl

/-! ### 4A. Finite Sign-Flip Gauge Group `SignFlipGauge m := Fin m → ℤˣ` (`2^m` elements) -/

/-- The finite discrete sign-flip gauge group of an `m`-neuron gated MLP (`2^m` elements,
each coordinate `±1 ∈ ℤˣ`). -/
abbrev SignFlipGauge (m : ℕ) := Fin m → ℤˣ

/-- Coercion of a unit sign `s : ℤˣ` to a nonzero real scalar `±1 : ℝ`. -/
def unitSignReal (s : ℤˣ) : ℝ := ((s : ℤ) : ℝ)

theorem unitSignReal_ne_zero (s : ℤˣ) : unitSignReal s ≠ 0 := by
  unfold unitSignReal
  rcases Int.units_eq_one_or s with rfl | rfl <;> norm_num

theorem unitSignReal_one : unitSignReal (1 : ℤˣ) = 1 := by
  simp [unitSignReal]

theorem unitSignReal_mul (a b : ℤˣ) :
    unitSignReal (a * b) = unitSignReal a * unitSignReal b := by
  simp [unitSignReal]

theorem unitSignReal_inv (s : ℤˣ) :
    unitSignReal s⁻¹ = (unitSignReal s)⁻¹ := by
  rcases Int.units_eq_one_or s with rfl | rfl <;> norm_num [unitSignReal]

/-- Action of `SignFlipGauge m` on `GatedMLP m U D`: scales `u j` by `±1` and `d j` by `(±1)⁻¹`. -/
instance signFlipMLPAction {m : ℕ} {U D : Type*} [NormedAddCommGroup U] [NormedSpace ℝ U]
    [NormedAddCommGroup D] [NormedSpace ℝ D] :
    MulAction (SignFlipGauge m) (GatedMLP m U D) where
  smul σ M :=
    { w := M.w
      u := fun j => unitSignReal (σ j) • M.u j
      d := fun j => (unitSignReal (σ j))⁻¹ • M.d j }
  one_smul M := by
    refine GatedMLP.ext rfl ?_ ?_
    · funext j; change unitSignReal (1 : ℤˣ) • M.u j = M.u j; simp [unitSignReal_one]
    · funext j; change (unitSignReal (1 : ℤˣ))⁻¹ • M.d j = M.d j; simp [unitSignReal_one]
  mul_smul σ τ M := by
    refine GatedMLP.ext rfl ?_ ?_
    · funext j
      change unitSignReal (σ j * τ j) • M.u j = unitSignReal (σ j) • (unitSignReal (τ j) • M.u j)
      rw [unitSignReal_mul, mul_smul]
    · funext j
      change (unitSignReal (σ j * τ j))⁻¹ • M.d j =
        (unitSignReal (σ j))⁻¹ • ((unitSignReal (τ j))⁻¹ • M.d j)
      rw [unitSignReal_mul, mul_inv_rev, mul_comm (unitSignReal (τ j))⁻¹, mul_smul]

/-- Nontrivial equivariant action of `SignFlipGauge m` on per-neuron edit fields `EditField m D`. -/
instance signFlipEditAction {m : ℕ} {D : Type*} [NormedAddCommGroup D] [NormedSpace ℝ D] :
    MulAction (SignFlipGauge m) (EditField m D) where
  smul σ Δd := ⟨fun j => (unitSignReal (σ j))⁻¹ • Δd.vec j⟩
  one_smul Δd := by
    apply EditField.ext
    funext j
    change (unitSignReal (1 : ℤˣ))⁻¹ • Δd.vec j = Δd.vec j
    simp [unitSignReal_one]
  mul_smul σ τ Δd := by
    apply EditField.ext
    funext j
    change (unitSignReal (σ j * τ j))⁻¹ • Δd.vec j =
      (unitSignReal (σ j))⁻¹ • ((unitSignReal (τ j))⁻¹ • Δd.vec j)
    rw [unitSignReal_mul, mul_inv_rev, mul_comm (unitSignReal (τ j))⁻¹, mul_smul]

/-- **Sign-Flip Gauge Invariance of Gated-MLP / SwiGLU Functional Writes:**
Directly applies `VerificationKernel.Mechanics.Recovered.EditGauge.mlp_gauge_invariant`. -/
theorem signFlip_mlpEval_invariant {m : ℕ} {U D : Type*}
    [NormedAddCommGroup U] [InnerProductSpace ℝ U] [NormedAddCommGroup D] [NormedSpace ℝ D]
    (act : ℝ → ℝ) (σ : SignFlipGauge m) (M : GatedMLP m U D) (x : U) :
    mlpEval act (σ • M) x = mlpEval act M x :=
  EditGauge.mlp_gauge_invariant Finset.univ act M.w M.u M.d
    (fun j => unitSignReal (σ j)) (fun j _ => unitSignReal_ne_zero (σ j)) x

/-- Sign-flip gauge preserves both `EditGauge.gauge_costs` per neuron. -/
theorem signFlip_gauge_costs_invariant {m : ℕ} {U D : Type*}
    [NormedAddCommGroup U] [NormedSpace ℝ U] [NormedAddCommGroup D] [NormedSpace ℝ D]
    (σ : SignFlipGauge m) (M : GatedMLP m U D) (Δd : EditField m D) (j : Fin m) :
    ‖(σ • M).u j‖ * ‖(σ • Δd).vec j‖ = ‖M.u j‖ * ‖Δd.vec j‖ ∧
      ‖(σ • Δd).vec j‖ / ‖(σ • M).d j‖ = ‖Δd.vec j‖ / ‖M.d j‖ :=
  EditGauge.gauge_costs (unitSignReal (σ j)) (unitSignReal_ne_zero (σ j))
    (M.u j) (M.d j) (Δd.vec j)

/-- Any finite `SignFlipGauge m`-stable configuration carrier `X` equipped with an equivariant
gated-MLP decoder `cfg : X → GatedMLP m U D` yields an explicit global cartesian section of
gauge-invariant functional writes `U → D`. -/
def signFlipReadoutSection {m : ℕ} {X : Type} [MulAction (SignFlipGauge m) X]
    {U D : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
    [NormedAddCommGroup D] [NormedSpace ℝ D]
    (act : ℝ → ℝ) (cfg : X → GatedMLP m U D)
    (heq : ∀ (σ : SignFlipGauge m) (x : X), cfg (σ • x) = σ • cfg x) :
    CartesianSectionGroupoid (invariantTransport (SignFlipGauge m) X (U → D)) :=
  invariantToCartesianSection (SignFlipGauge m) X (U → D)
    (fun x => mlpEval act (cfg x))
    (fun σ x => by
      funext v
      rw [heq σ x]
      exact signFlip_mlpEval_invariant act σ (cfg x) v)

/-- **Wing 2 Descent Equivalence for Sign-Flip Gauge-Invariant Gated-MLP Reads:**
Global sign-flip-invariant exact-read sections over `ActionGroupoid (SignFlipGauge m) X` are
canonically equivalent to literal finite Čech descent data over `GaugeFrameGroupoid`. -/
def signFlipReadout_equiv_descent {m : ℕ} (X : Type) [Fintype X] [MulAction (SignFlipGauge m) X]
    (U D : Type*) :
    CartesianSectionGroupoid (invariantTransport (SignFlipGauge m) X (U → D)) ≌
      CechDescentGroupoid
        (canonicalCechSectionRestrictionData
          (gaugeFrameEffectiveCover (SignFlipGauge m) X)
          (invariantTransport (SignFlipGauge m) X (U → D))) :=
  gaugeInvariant_cartesianSections_equiv_descent (SignFlipGauge m) X (U → D)

/-- **Wing 2 Descent Equivalence for Nontrivial Sign-Flip-Equivariant Neuron Edit Fields:**
Global sign-flip-equivariant per-neuron edit fields `EditField m D` are canonically equivalent
to literal finite Čech descent data over `GaugeFrameGroupoid`. -/
def signFlipEditField_equiv_descent {m : ℕ} (X : Type) [Fintype X] [MulAction (SignFlipGauge m) X]
    (D : Type*) [NormedAddCommGroup D] [NormedSpace ℝ D] :
    CartesianSectionGroupoid (equivariantTransport (SignFlipGauge m) X (EditField m D)) ≌
      CechDescentGroupoid
        (canonicalCechSectionRestrictionData
          (gaugeFrameEffectiveCover (SignFlipGauge m) X)
          (equivariantTransport (SignFlipGauge m) X (EditField m D))) :=
  gaugeEquivariant_cartesianSections_equiv_descent (SignFlipGauge m) X (EditField m D)

/-- **Explicit Wing 2 Inhabitant on the Sign-Flip Orbit of ANY Gated MLP / SwiGLU:**
For ANY `m`-neuron gated MLP `M` over ANY real spaces `U, D` and ANY activation `act`
(e.g. `EditGauge.silu`), the canonical finite orbit carrier `X = SignFlipGauge m` yields an
actual inhabited literal finite Čech descent datum whose underlying global section is `mlpEval`. -/
def signFlipOrbitDescentDatum {m : ℕ} {U D : Type*}
    [NormedAddCommGroup U] [InnerProductSpace ℝ U] [NormedAddCommGroup D] [NormedSpace ℝ D]
    (act : ℝ → ℝ) (M : GatedMLP m U D) :
    CechDescentGroupoid
      (canonicalCechSectionRestrictionData
        (gaugeFrameEffectiveCover (SignFlipGauge m) (SignFlipGauge m))
        (invariantTransport (SignFlipGauge m) (SignFlipGauge m) (U → D))) :=
  (signFlipReadout_equiv_descent (m := m) (SignFlipGauge m) U D).functor.obj
    (signFlipReadoutSection act (fun σ : SignFlipGauge m => σ • M)
      (fun σ τ => mul_smul σ τ M))

/-- Explicit inhabited nontrivial equivariant Čech descent datum for a per-neuron edit field
`Δd` on the sign-flip orbit of any gated MLP. -/
def signFlipOrbitEditDescentDatum {m : ℕ} {D : Type*}
    [NormedAddCommGroup D] [NormedSpace ℝ D] (Δd : EditField m D) :
    CechDescentGroupoid
      (canonicalCechSectionRestrictionData
        (gaugeFrameEffectiveCover (SignFlipGauge m) (SignFlipGauge m))
        (equivariantTransport (SignFlipGauge m) (SignFlipGauge m) (EditField m D))) :=
  (signFlipEditField_equiv_descent (m := m) (SignFlipGauge m) D).functor.obj
    (equivariantToCartesianSection (SignFlipGauge m) (SignFlipGauge m) (EditField m D)
      (fun σ => σ • Δd) (fun σ τ => mul_smul σ τ Δd))

/-! ### 4B. Finite Neuron-Permutation Gauge Group `PermGauge m := Equiv.Perm (Fin m)` (`m!` elements) -/

/-- The finite neuron-permutation gauge group of an `m`-neuron gated MLP (`m!` elements). -/
abbrev PermGauge (m : ℕ) := Equiv.Perm (Fin m)

/-- Action of `PermGauge m` on `GatedMLP m U D` by permuting neuron indices. -/
instance permMLPAction {m : ℕ} {U D : Type*} :
    MulAction (PermGauge m) (GatedMLP m U D) where
  smul π M :=
    { w := fun j => M.w (π⁻¹ j)
      u := fun j => M.u (π⁻¹ j)
      d := fun j => M.d (π⁻¹ j) }
  one_smul M := by cases M; rfl
  mul_smul π ρ M := by
    refine GatedMLP.ext ?_ ?_ ?_
    · funext j; change M.w ((π * ρ)⁻¹ j) = M.w (ρ⁻¹ (π⁻¹ j)); simp [mul_inv_rev]
    · funext j; change M.u ((π * ρ)⁻¹ j) = M.u (ρ⁻¹ (π⁻¹ j)); simp [mul_inv_rev]
    · funext j; change M.d ((π * ρ)⁻¹ j) = M.d (ρ⁻¹ (π⁻¹ j)); simp [mul_inv_rev]

/-- Nontrivial equivariant action of `PermGauge m` on per-neuron edit fields `EditField m D`. -/
instance permEditAction {m : ℕ} {D : Type*} :
    MulAction (PermGauge m) (EditField m D) where
  smul π Δd := ⟨fun j => Δd.vec (π⁻¹ j)⟩
  one_smul Δd := by cases Δd; rfl
  mul_smul π ρ Δd := by
    apply EditField.ext
    funext j
    change Δd.vec ((π * ρ)⁻¹ j) = Δd.vec (ρ⁻¹ (π⁻¹ j))
    simp [mul_inv_rev]

/-- **Neuron-Permutation Gauge Invariance of Gated-MLP / SwiGLU Functional Writes**
(directly via Mathlib's `Fintype.sum_equiv`, matching the pre-build collision check). -/
theorem perm_mlpEval_invariant {m : ℕ} {U D : Type*}
    [NormedAddCommGroup U] [InnerProductSpace ℝ U] [NormedAddCommGroup D] [NormedSpace ℝ D]
    (act : ℝ → ℝ) (π : PermGauge m) (M : GatedMLP m U D) (x : U) :
    mlpEval act (π • M) x = mlpEval act M x :=
  Fintype.sum_equiv π⁻¹
    (fun j => EditGauge.gluWrite act (M.w (π⁻¹ j)) (M.u (π⁻¹ j)) (M.d (π⁻¹ j)) x)
    (fun j => EditGauge.gluWrite act (M.w j) (M.u j) (M.d j) x)
    (fun _ => rfl)

/-- Any finite `PermGauge m`-stable configuration carrier `X` with an equivariant MLP decoder
yields an explicit global cartesian section of permutation-invariant functional writes. -/
def permReadoutSection {m : ℕ} {X : Type} [MulAction (PermGauge m) X]
    {U D : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
    [NormedAddCommGroup D] [NormedSpace ℝ D]
    (act : ℝ → ℝ) (cfg : X → GatedMLP m U D)
    (heq : ∀ (π : PermGauge m) (x : X), cfg (π • x) = π • cfg x) :
    CartesianSectionGroupoid (invariantTransport (PermGauge m) X (U → D)) :=
  invariantToCartesianSection (PermGauge m) X (U → D)
    (fun x => mlpEval act (cfg x))
    (fun π x => by
      funext v
      rw [heq π x]
      exact perm_mlpEval_invariant act π (cfg x) v)

/-- **Wing 2 Descent Equivalence for Neuron-Permutation-Invariant Gated-MLP Reads.** -/
def permReadout_equiv_descent {m : ℕ} (X : Type) [Fintype X] [MulAction (PermGauge m) X]
    (U D : Type*) :
    CartesianSectionGroupoid (invariantTransport (PermGauge m) X (U → D)) ≌
      CechDescentGroupoid
        (canonicalCechSectionRestrictionData
          (gaugeFrameEffectiveCover (PermGauge m) X)
          (invariantTransport (PermGauge m) X (U → D))) :=
  gaugeInvariant_cartesianSections_equiv_descent (PermGauge m) X (U → D)

/-- **Wing 2 Descent Equivalence for Nontrivial Permutation-Equivariant Neuron Edit Fields.** -/
def permEditField_equiv_descent {m : ℕ} (X : Type) [Fintype X] [MulAction (PermGauge m) X]
    (D : Type*) :
    CartesianSectionGroupoid (equivariantTransport (PermGauge m) X (EditField m D)) ≌
      CechDescentGroupoid
        (canonicalCechSectionRestrictionData
          (gaugeFrameEffectiveCover (PermGauge m) X)
          (equivariantTransport (PermGauge m) X (EditField m D))) :=
  gaugeEquivariant_cartesianSections_equiv_descent (PermGauge m) X (EditField m D)

/-- **Explicit Wing 2 Inhabitant on the Neuron-Permutation Orbit of ANY Gated MLP / SwiGLU.** -/
def permOrbitDescentDatum {m : ℕ} {U D : Type*}
    [NormedAddCommGroup U] [InnerProductSpace ℝ U] [NormedAddCommGroup D] [NormedSpace ℝ D]
    (act : ℝ → ℝ) (M : GatedMLP m U D) :
    CechDescentGroupoid
      (canonicalCechSectionRestrictionData
        (gaugeFrameEffectiveCover (PermGauge m) (PermGauge m))
        (invariantTransport (PermGauge m) (PermGauge m) (U → D))) :=
  (permReadout_equiv_descent (m := m) (PermGauge m) U D).functor.obj
    (permReadoutSection act (fun π : PermGauge m => π • M)
      (fun π ρ => mul_smul π ρ M))

end EditGaugeInstantiation

end AtlasWhitebox.Descent.DescentGaugeInhabitant
