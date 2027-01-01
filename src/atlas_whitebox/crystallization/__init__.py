"""crystallization/ -- THE CRYSTALLIZATION INSTRUMENT SUITE (s126; the SC-902 lift queue).

Three readers that ask one question of a net's weights: HAS A DECLARED STRUCTURE CRYSTALLIZED
INTO THIS CODE?  Each was born in the s125 chess-representation work
(`relic_bridge/chess_representation/`, EXPLORATORY -- DISCLOSED) as a lane-local implementation
over an 8x8 board, and each is lifted here in its general form, because the toolbox is the locus
of capability and none of the three is chess-specific:

  `ceiling.py`          THE CEILING-SATURATION RUNG.  An observed capture curve against the
                        Eckart-Young bound on the target itself.  Saturation is a crystallization
                        certificate THAT NEEDS NO NULL -- it is a bound saturation on the real
                        object, not a separation from a resample.  (And it replaces a curve that
                        IS vacuous: the raw concentration curve it sits beside is met by a
                        permuted-label design, which is why the rung, not the curve, was lifted.)

  `invariant_split.py`  THE DISPLACEMENT-INVARIANT SPLIT READER.  Split a pair matrix over a
                        vertex set into the part that is a function of the displacement class
                        alone plus the per-pair residual -- the exact orthogonal projection onto
                        the class-indicator span -- with an EXACT analytic null
                        (C_realized - 1) / (n^2 - 1).

  `smoothness.py`       THE GRAPH-LAPLACIAN SMOOTHNESS READER.  The Rayleigh quotient of a
                        vertex-indexed code against its graph's combinatorial Laplacian -- the
                        energy-weighted mean Laplacian eigenvalue -- with an EXACT permutation
                        null tr(L)/(n-1), DERIVED here and verified by exhaustive enumeration.
                        THE LIFT PAYS A CORRECTION: the s125 reader printed tr(L)/n, which its
                        own sampled band already contradicted.  See that module's THE CORRECTION.

THE FAMILY LAW -- THE ANALYTIC-REFERENCE DISCIPLINE.  What these three share, and what no parent
drawer carries, is that every structural statistic is scored against an EXACTLY COMPUTED
REFERENCE rather than against a resample: a FLOOR (the analytic null a structureless object
would reach) or a BOUND (the ceiling the best possible object could reach).  A sampled band is
kept as a CHECK ON THE MACHINERY -- a band that disagrees with its analytic value means the
implementation is wrong, which is exactly how the smoothness correction above was found -- and
never as the authority.

NAME DISAMBIGUATION (three unrelated senses of the word live in this tree, and a reader arriving
by grep needs the fence):
  * `atlas/crystallize.py`             -- the Myhill-Nerode/bisimulation PARTITION-REFINEMENT
                                          operator on declared finite systems.  A state quotient.
  * `reasoner/crystallization_policy.py` -- the policy governing when an exploratory read is
                                          crystallized into a drawer.  A process rule.
  * THIS PACKAGE                       -- the MEASUREMENT: has a declared geometry crystallized
                                          into a code's weights?  A read.

SUBSTRATE (CLAUDE.md's standing header requirement): these are INSTRUMENT readers -- `harness` in
the organism's typing -- and they read NET weights.  Nothing here is a mind function, nothing here
is tutored, and no organism weight is ever written by this package.

NONCLAIMS.  Each reader reports a statistic and a typed verdict against its own reference.  None
of them claims that a crystallized code is USED for anything downstream; none claims causal
mediation; none claims that a structure absent from these readings is absent from the net.  A
verdict is about the declared structure the caller supplied and nothing else.

Import drawers BY MODULE PATH (`from atlas_whitebox.crystallization import ceiling`).  This
`__init__` deliberately exports nothing.
"""
