"""typed_transport.consumed — consumed-type decomposition and block interaction geometry.

Which type does the decision actually CONSUME? [159] proves the bridge is consumed (κ, a scalar);
[170]/[171] show transport is type-structured; the consumer pullback c_s has its own type profile. This
is their JOIN: the bridge-carried signal that actually reaches the margin, decomposed by type.

Per state s, in tap coordinates (types partition the taps):

    g_s   = B_s B_sᵀ c_s              the bridge-projected consumer pullback
    a_τ(s) = Σ_{i∈τ} c_{s,i} · g_{s,i}    the per-type CONSUMED mass (SIGNED — consumption can oppose transport)

with the EXACT CLOSURE IDENTITY (the fan-style residual→0 verification)

    Σ_τ a_τ(s) = c_sᵀ B_s B_sᵀ c_s = ‖B_sᵀ c_s‖².

The identity is verified on EVERY call: a violated identity RAISES (never returns silently). Because the
identity is algebraic in whatever bridge (U, sv) is passed, it is EXACT for the top-b_eps bridge as much
as the full one — g_s is defined FROM the given (U, sv) via B_s B_sᵀ = U diag(sv²) Uᵀ. The normalized
shares â_τ = a_τ/Σa_τ are the CONSUMED-TYPE PROFILE — the third profile, distinct from the transport
profile (typed_transport.profile) and the consumer profile (b=1 on c_s).

Banked-data-only: the [159] organ-0 npzs carry U_topb + sv; state_prep carries c_s. Zero forwards.

The C96/C103 lift retains the complete type-by-type Gram instead of immediately taking row sums.  Let
``c = Σ_τ c_τ`` be the partition of the consumer by tap type and ``v_τ = Bᵀc_τ``.  Then

    A_τρ = v_τᵀv_ρ,       a_τ = Σ_ρ A_τρ,       Σ_τρ A_τρ = ‖Bᵀc‖².

``consumed_type_blocks`` certifies both coarsenings against ``consumed_type_decomposition`` on every
call.  Its normalized supported block ``R`` is the Gram of the unit type images and separates the
interaction orientation from each type's transported magnitude.
"""
from __future__ import annotations
import numpy as np

def _closure_residual(a_tau_sum, norm2):
    return abs(float(a_tau_sum) - float(norm2))

def consumed_type_decomposition(U, sv, c_s, type_codes, K, *, b=None, rtol=1e-09, atol=1e-12):
    """The a_τ consumed-type decomposition with the mandatory closure check.

    U (n_taps, ≥b) left singular basis; sv (≥b,) singular values; c_s (n_taps,) consumer pullback;
    type_codes (n_taps,) in 0..K-1 (the PARTITION). b defaults to U's column count.

    Returns dict(a_tau (K,), consumed_shares (K,), total, closure_resid, closure_ok, b_used). RAISES if
    the partition is broken (a tap with an out-of-range code silently drops from every block — the closure
    then FAILS) or if |Σa_τ − ‖B_sᵀc_s‖²| > max(atol, rtol·‖B_sᵀc_s‖²) (the residual→0 verification).
    """
    U = np.asarray(U, np.float64)
    sv = np.asarray(sv, np.float64)
    c_s = np.asarray(c_s, np.float64)
    codes = np.asarray(type_codes, np.int64)
    n_taps = U.shape[0]
    if c_s.shape[0] != n_taps or codes.shape[0] != n_taps:
        raise ValueError(f'shape mismatch: U {U.shape}, c_s {c_s.shape}, codes {codes.shape}')
    b = U.shape[1] if b is None else min(int(b), U.shape[1])
    Ub = U[:, :b]
    svb = sv[:b]
    Uc = Ub.T @ c_s
    scaled = svb ** 2 * Uc
    g = Ub @ scaled
    a_i = c_s * g
    a_tau = np.zeros(K, np.float64)
    for t in range(K):
        a_tau[t] = a_i[codes == t].sum()
    norm2 = float((scaled * Uc).sum())
    resid = _closure_residual(a_tau.sum(), norm2)
    bar = max(atol, rtol * abs(norm2))
    closure_ok = resid <= bar
    if not closure_ok:
        raise ValueError(f'consumed-type CLOSURE VIOLATED: |Σa_τ − ‖B_sᵀc_s‖²| = {resid:.3e} > {bar:.3e} (Σa_τ={float(a_tau.sum())!r}, ‖B_sᵀc_s‖²={norm2!r}) — the types do not partition the taps, or the bridge/consumer are inconsistent. Refusing (residual→0 is the verification).')
    total = float(a_tau.sum())
    shares = a_tau / total if total != 0.0 else np.zeros(K, np.float64)
    return dict(a_tau=a_tau, consumed_shares=shares, total=total, norm_Bt_c_sq=norm2, closure_resid=resid, closure_ok=True, b_used=int(b))

def consumed_type_blocks(U, sv, c_s, type_codes, K, *, b=None, rtol=1e-09, atol=1e-12):
    """Return and certify the full C96/C103 consumed type-block interaction matrix.

    The inputs and ``b`` convention are the same as :func:`consumed_type_decomposition`.  For each
    type ``τ``, this reader forms the bridge image

        ``v_τ = diag(sv[:b]) @ U[:, :b].T @ c_τ``

    without materializing the dense tap-space Gram ``B Bᵀ``.  It returns:

    ``A``
        ``A[τ,ρ] = v_τ @ v_ρ``.  This is a symmetric positive-semidefinite Gram; negative
        off-diagonals are across-type interference, not negative transported magnitude.
    ``a_tau``
        Row sums of ``A``.  They must recover the existing signed consumed-type parent exactly.
    ``diagonal`` / ``R`` / ``support_mask``
        Per-type magnitudes ``A[τ,τ]`` and the normalized Gram on types whose magnitude clears the
        declared numerical support floor.  Unsupported rows/columns of ``R`` are zero.
    ``type_images``
        The ``v_τ`` rows.  This makes the right-basis ``O(b)`` gauge certificate directly testable:
        ``(VQ)(VQ)ᵀ == VVᵀ``.
    residual fields
        Parent row recovery, scalar total recovery, symmetry, PSD, Cauchy–Schwarz, and supported
        unit-diagonal bars.  A failed bar raises; a partial type partition therefore cannot silently
        issue a certificate.

    This is an exact banked-data read.  It licenses the block geometry at the declared top-``b``
    bridge grain; it does not by itself license an active-organ or fresh-population claim.
    """
    U = np.asarray(U, np.float64)
    sv = np.asarray(sv, np.float64)
    c_s = np.asarray(c_s, np.float64)
    raw_codes = np.asarray(type_codes)
    if U.ndim != 2 or U.shape[0] == 0 or U.shape[1] == 0:
        raise ValueError(f'consumed_type_blocks: U must be a non-empty matrix, got {U.shape}')
    if sv.ndim != 1 or c_s.ndim != 1 or raw_codes.ndim != 1:
        raise ValueError('consumed_type_blocks: sv, c_s, and type_codes must be one-dimensional')
    if c_s.shape[0] != U.shape[0] or raw_codes.shape[0] != U.shape[0]:
        raise ValueError(f'shape mismatch: U {U.shape}, c_s {c_s.shape}, codes {raw_codes.shape}')
    if not isinstance(K, (int, np.integer)) or int(K) <= 0:
        raise ValueError(f'consumed_type_blocks: K must be a positive integer, got {K!r}')
    K = int(K)
    if not (np.all(np.isfinite(U)) and np.all(np.isfinite(sv)) and np.all(np.isfinite(c_s))):
        raise ValueError('consumed_type_blocks: U, sv, and c_s must be finite')
    codes = raw_codes.astype(np.int64)
    if not np.all(raw_codes == codes):
        raise ValueError('consumed_type_blocks: type_codes must be integer-valued')
    if np.any(codes < 0) or np.any(codes >= K):
        raise ValueError('consumed_type_blocks: type_codes do not form a complete 0..K-1 partition')
    if b is None:
        b = U.shape[1]
    if not isinstance(b, (int, np.integer)) or int(b) <= 0:
        raise ValueError(f'consumed_type_blocks: b must be a positive integer, got {b!r}')
    b = min(int(b), U.shape[1])
    if sv.shape[0] < b:
        raise ValueError(f'consumed_type_blocks: sv has length {sv.shape[0]} but b={b}')
    Ub = U[:, :b]
    svb = sv[:b]
    type_images = np.zeros((K, b), np.float64)
    for tau in range(K):
        mask = codes == tau
        type_images[tau] = svb * (Ub[mask].T @ c_s[mask])
    A = type_images @ type_images.T
    a_tau = A.sum(axis=1)
    diagonal = np.diag(A).copy()
    total = float(A.sum())
    parent = consumed_type_decomposition(U, sv, c_s, codes, K, b=b, rtol=rtol, atol=atol)
    row_recovery_residual = float(np.max(np.abs(a_tau - parent['a_tau'])))
    total_residual = abs(total - float(parent['norm_Bt_c_sq']))
    symmetry_residual = float(np.max(np.abs(A - A.T)))
    A_sym = 0.5 * (A + A.T)
    min_eigenvalue = float(np.linalg.eigvalsh(A_sym).min())
    psd_residual = max(0.0, -min_eigenvalue)
    diagonal_residual = max(0.0, -float(diagonal.min()))
    scale = max(float(np.max(np.abs(A))), abs(total))
    support_floor = max(float(atol), float(rtol) * max(float(diagonal.max()), 0.0))
    support_mask = diagonal > support_floor
    R = np.zeros_like(A)
    supported = np.flatnonzero(support_mask)
    if supported.size:
        denom = np.sqrt(np.outer(diagonal[supported], diagonal[supported]))
        R[np.ix_(supported, supported)] = A[np.ix_(supported, supported)] / denom
        unit_diagonal_residual = float(np.max(np.abs(np.diag(R)[supported] - 1.0)))
    else:
        unit_diagonal_residual = 0.0
    cs_bound = np.sqrt(np.maximum(0.0, np.outer(diagonal, diagonal)))
    cauchy_schwarz_residual = float(np.max(np.maximum(np.abs(A) - cs_bound, 0.0)))
    row_bar = max(float(atol), float(rtol) * float(np.max(np.abs(parent['a_tau']))))
    total_bar = max(float(atol), float(rtol) * abs(float(parent['norm_Bt_c_sq'])))
    matrix_bar = max(float(atol), float(rtol) * scale)
    failures = []
    for name, residual, bar in (('row parent recovery', row_recovery_residual, row_bar), ('scalar parent recovery', total_residual, total_bar), ('symmetry', symmetry_residual, matrix_bar), ('positive semidefiniteness', psd_residual, matrix_bar), ('diagonal non-negativity', diagonal_residual, matrix_bar), ('Cauchy-Schwarz', cauchy_schwarz_residual, matrix_bar), ('supported R unit diagonal', unit_diagonal_residual, matrix_bar)):
        if residual > bar:
            failures.append(f'{name} {residual:.3e} > {bar:.3e}')
    if failures:
        raise ValueError('consumed-type block certificate FAILED: ' + '; '.join(failures))
    return dict(A=A, a_tau=a_tau, diagonal=diagonal, R=R, support_mask=support_mask, type_images=type_images, total=total, norm_Bt_c_sq=float(parent['norm_Bt_c_sq']), row_recovery_residual=row_recovery_residual, total_residual=total_residual, symmetry_residual=symmetry_residual, min_eigenvalue=min_eigenvalue, psd_residual=psd_residual, diagonal_residual=diagonal_residual, cauchy_schwarz_residual=cauchy_schwarz_residual, unit_diagonal_residual=unit_diagonal_residual, support_floor=support_floor, closure_ok=True, b_used=int(b), scope='banked_top_b_consumed_type_blocks')

def source_conditioned_type_delivery(U, sv, Vt, c_s, type_codes, K, x, *, b=None, source_frame_id, x_frame_id, rtol=1e-09, atol=1e-12):
    """Certify C104's source-conditioned signed local-delivery fan.

    ``consumed_type_blocks`` closes the consumer-accessible geometry but forgets which direction in
    the bridge's source space is realized. This reader adds a declared source coordinate ``x`` in
    the SAME right-singular/source frame as ``Vt``. At retained rank ``b`` it computes

        h_tau = B_b.T @ c_tau
        q_tau = x.T @ h_tau / (||x|| sqrt(d_tau))
        m_tau = x.T @ h_tau
        sum_tau m_tau = c.T @ B_b @ x.

    The supported augmented Gram ``[[1, q.T], [q, R]]`` must be PSD and its lower block must recover
    the independently computed C103 parent. ``m_tau`` is an exact *local derivative* through the
    declared bridge/consumer path, not the finite result of scaling/removing the source.

    ``source_frame_id`` and ``x_frame_id`` are mandatory provenance identifiers and must match.
    Matching strings are not treated as physical proof: a realized-source caller must separately
    certify that the coordinates reconstruct the actual component writes. Algebra alone cannot
    detect a coherently mislabeled frame.

    A numerically zero source has no normalized direction. It returns an explicit ``VOID`` with
    ``q=None`` rather than forging a zero cosine. A non-zero source whose signed delivery sums to
    zero still closes, but its relative conditioning/radius is likewise VOID.
    """
    U = np.asarray(U, np.float64)
    sv = np.asarray(sv, np.float64)
    Vt = np.asarray(Vt, np.float64)
    c_s = np.asarray(c_s, np.float64)
    x = np.asarray(x, np.float64)
    if not isinstance(source_frame_id, str) or not source_frame_id:
        raise ValueError('source_conditioned_type_delivery: source_frame_id must be a non-empty string')
    if not isinstance(x_frame_id, str) or not x_frame_id:
        raise ValueError('source_conditioned_type_delivery: x_frame_id must be a non-empty string')
    if source_frame_id != x_frame_id:
        raise ValueError(f'source-conditioned frame mismatch: source_frame_id={source_frame_id!r}, x_frame_id={x_frame_id!r}')
    if Vt.ndim != 2 or x.ndim != 1:
        raise ValueError(f'source_conditioned_type_delivery: Vt must be a matrix and x a vector, got {Vt.shape}, {x.shape}')
    if not (np.all(np.isfinite(Vt)) and np.all(np.isfinite(x))):
        raise ValueError('source_conditioned_type_delivery: Vt and x must be finite')
    if Vt.shape[1] != x.shape[0]:
        raise ValueError(f'source_conditioned_type_delivery: Vt source width {Vt.shape[1]} != x length {x.shape[0]}')
    if b is None:
        b = U.shape[1]
    if not isinstance(b, (int, np.integer)) or int(b) <= 0:
        raise ValueError(f'source_conditioned_type_delivery: b must be a positive integer, got {b!r}')
    b = min(int(b), U.shape[1])
    if Vt.shape[0] < b:
        raise ValueError(f'source_conditioned_type_delivery: Vt has {Vt.shape[0]} rows but b={b}')
    if sv.ndim != 1 or sv.shape[0] < b:
        raise ValueError(f'source_conditioned_type_delivery: sv has shape {sv.shape} but b={b}')
    parent = consumed_type_blocks(U, sv, c_s, type_codes, K, b=b, rtol=rtol, atol=atol)
    Vtb = Vt[:b]
    frame_gram = Vtb @ Vtb.T
    frame_orthogonality_residual = float(np.max(np.abs(frame_gram - np.eye(b))))
    h_tau = parent['type_images'] @ Vtb
    A_from_source = h_tau @ h_tau.T
    A_parent_recovery_residual = float(np.max(np.abs(A_from_source - parent['A'])))
    diagonal = parent['diagonal']
    support_mask = parent['support_mask']
    supported = np.flatnonzero(support_mask)
    R_from_source = np.zeros_like(parent['R'])
    if supported.size:
        denom = np.sqrt(np.outer(diagonal[supported], diagonal[supported]))
        R_from_source[np.ix_(supported, supported)] = A_from_source[np.ix_(supported, supported)] / denom
    R_parent_recovery_residual = float(np.max(np.abs(R_from_source - parent['R'])))
    projected_x = Vtb @ x
    m_tau = parent['type_images'] @ projected_x
    tap_delivery = U[:, :b] @ (sv[:b] * projected_x)
    direct_delivery = float(c_s @ tap_delivery)
    total_delivery = float(m_tau.sum())
    delivery_recovery_residual = abs(total_delivery - direct_delivery)
    source_norm = float(np.linalg.norm(x))
    source_floor = max(float(atol), float(rtol) * max(float(np.linalg.norm(x, ord=np.inf)), 0.0))
    matrix_scale = float(np.max(np.abs(parent['A'])))
    matrix_bar = max(float(atol), float(rtol) * matrix_scale)
    unit_bar = max(float(atol), float(rtol))
    delivery_bar = max(float(atol), float(rtol) * max(abs(direct_delivery), float(np.abs(m_tau).sum())))
    failures = []
    for name, residual, bar in (('source-frame orthogonality', frame_orthogonality_residual, unit_bar), ('C103 A parent recovery', A_parent_recovery_residual, matrix_bar), ('C103 R parent recovery', R_parent_recovery_residual, matrix_bar), ('delivery fan recovery', delivery_recovery_residual, delivery_bar)):
        if residual > bar:
            failures.append(f'{name} {residual:.3e} > {bar:.3e}')
    if failures:
        raise ValueError('source-conditioned type-delivery certificate FAILED: ' + '; '.join(failures))
    common = dict(A=parent['A'], diagonal=diagonal, d=diagonal, R=parent['R'], support_mask=support_mask, h_tau=h_tau, m_tau=m_tau, total_delivery=total_delivery, direct_delivery=direct_delivery, tap_delivery=tap_delivery, source_norm=source_norm, projected_x=projected_x, source_frame_id=source_frame_id, x_frame_id=x_frame_id, source_frame_orthogonality_residual=frame_orthogonality_residual, A_parent_recovery_residual=A_parent_recovery_residual, R_parent_recovery_residual=R_parent_recovery_residual, delivery_recovery_residual=delivery_recovery_residual, b_used=int(b), closure_ok=True, certificate_ok=True, scope='source_conditioned_top_b_store_mediated_delivery', operation_type='local_derivative')
    if source_norm <= source_floor:
        return dict(**common, q=None, augmented_R=None, augmented_min_eigenvalue=None, augmented_psd_residual=None, augmented_symmetry_residual=None, augmented_unit_diagonal_residual=None, q_bound_residual=None, q_identity_residual=None, source_valid=False, conditioning_valid=False, orientation=0, kappa_m=None, radius_m=None, robustness=None, disposition='VOID', void_reason='zero_source_norm')
    q = np.zeros(int(K), np.float64)
    if supported.size:
        q[supported] = m_tau[supported] / (source_norm * np.sqrt(diagonal[supported]))
    R_supported = R_from_source[np.ix_(supported, supported)]
    q_supported = q[supported]
    augmented_R = np.block([[np.ones((1, 1), np.float64), q_supported[None, :]], [q_supported[:, None], R_supported]])
    augmented_symmetry_residual = float(np.max(np.abs(augmented_R - augmented_R.T)))
    augmented_unit_diagonal_residual = float(np.max(np.abs(np.diag(augmented_R) - 1.0)))
    augmented_min_eigenvalue = float(np.linalg.eigvalsh(0.5 * (augmented_R + augmented_R.T)).min())
    augmented_psd_residual = max(0.0, -augmented_min_eigenvalue)
    q_bound_residual = max(0.0, float(np.max(np.abs(q_supported), initial=0.0)) - 1.0)
    q_identity_residual = float(np.max(np.abs(m_tau[supported] - source_norm * np.sqrt(diagonal[supported]) * q_supported), initial=0.0))
    aug_failures = []
    for name, residual in (('augmented symmetry', augmented_symmetry_residual), ('augmented unit diagonal', augmented_unit_diagonal_residual), ('augmented positive semidefiniteness', augmented_psd_residual), ('source/type cosine bound', q_bound_residual), ('source-conditioned delivery identity', q_identity_residual)):
        if residual > unit_bar:
            aug_failures.append(f'{name} {residual:.3e} > {unit_bar:.3e}')
    if aug_failures:
        raise ValueError('source-conditioned augmented-Gram certificate FAILED: ' + '; '.join(aug_failures))
    gross_delivery = float(np.abs(m_tau).sum())
    conditioning_floor = max(float(atol), float(rtol) * gross_delivery)
    conditioning_valid = abs(total_delivery) > conditioning_floor
    orientation = 0
    robustness = None
    kappa_m = radius_m = None
    if conditioning_valid:
        orientation = 1 if total_delivery > 0.0 else -1
        from ..control.cancellation import fixed_fan_robustness
        robustness = fixed_fan_robustness(orientation * m_tau, abs(total_delivery), rtol=rtol, atol=atol)
        kappa_m = float(robustness['kappa'])
        radius_m = float(robustness['radius'])
    return dict(**common, q=q, augmented_R=augmented_R, augmented_min_eigenvalue=augmented_min_eigenvalue, augmented_psd_residual=augmented_psd_residual, augmented_symmetry_residual=augmented_symmetry_residual, augmented_unit_diagonal_residual=augmented_unit_diagonal_residual, q_bound_residual=q_bound_residual, q_identity_residual=q_identity_residual, source_valid=True, conditioning_valid=conditioning_valid, orientation=orientation, kappa_m=kappa_m, radius_m=radius_m, robustness=robustness, disposition='PASS' if conditioning_valid else 'PASS_WITH_CONDITIONING_VOID', void_reason=None if conditioning_valid else 'zero_total_delivery')
