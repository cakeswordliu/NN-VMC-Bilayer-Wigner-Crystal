"""
Exact LLL Coherent State wavefunction for Bilayer Wigner Crystal — Phase III
(Centered Square, Narasimhan & Ho, PRB 52, 12291, 1995).

This module provides the analytic "backbone" for the physics-informed residual
ansatz. The coherent state is:

    log_phi(r, R) = -(|r - R|^2) / (4 ell_B^2)
                   + i (x R_y - y R_x) / (2 ell_B^2)

This is the exact single-particle LLL orbital centered at site R.
Key property: the kinetic energy T = (p + A)^2 / 2 acting on this state
gives T phi = (1/2) phi (in units where hbar = ell_B = 1), so the
diamagnetic |A|^2 divergence is exactly cancelled by the kinetic cross-terms.

The many-body "base" wavefunction is the product of two Slater determinants:
    psi_base = det[phi(r_i^up, R_j^up)] * det[phi(r_k^dn, R_l^dn)]

in log space:
    log_psi_base = log_det_up + log_det_dn  (complex-valued)

Physics parameters (Phase III / Centered Square):
  N_UP = N_DOWN = 6   (6 electrons per layer, 12 total)
  nu = 1/5
  L = sqrt(120 * pi) * ell_B   (square box for 12 electrons at nu=1/5)
  D_LAYER = 2.38 ell_B         (Phase III boundary d/a ~ 0.6, Narasimhan & Ho)
  ELL_B = 1.0

Lattice sites (Phase III: Centered Square):
  R_up:  6 points on a rectangular grid spanning the PBC box (3 cols x 2 rows)
  R_down: same grid shifted by (Lx/6, Ly/4) — centered-square stagger
"""

import math
import jax
import jax.numpy as jnp
import numpy as np

# ======================== Physical constants ========================
N_ELEC   = 12
N_UP     = 6
N_DOWN   = 6
NU       = 1.0 / 5.0
ELL_B    = 1.0
D_LAYER  = 2.38     # Phase III (Centered Square), d/a ~ 0.6

# Box: Area = N_total * 2*pi*ell_B^2 / nu
L_BOX = math.sqrt(N_ELEC * 2 * math.pi * ELL_B**2 / NU)
# = sqrt(120*pi) ≈ 19.416 ell_B

# Wigner-Seitz radius per layer: pi*a_WS^2 = 1/n, n = N_UP/L^2
a_WS = 1.0 / math.sqrt(math.pi * N_UP / L_BOX**2)

print(f"[bilayer_coherent_state] L_BOX = {L_BOX:.4f} ell_B")
print(f"[bilayer_coherent_state] a_WS  = {a_WS:.4f} ell_B")
print(f"[bilayer_coherent_state] D/a   = {D_LAYER/a_WS:.4f}")


def make_centered_square_lattice(L: float, n_per_layer: int = 6):
    """
    Centered Square Phase III lattice sites for a square box of side L.

    For N=6 per layer, we use a 3x2 rectangular grid (3 cols, 2 rows):
      spacing_x = L/3,  spacing_y = L/2
      R_up:  (ix * L/3, iy * L/2) for ix in {0,1,2}, iy in {0,1}
      R_down: shifted by (L/6, L/4) — centers between up-sites in both directions

    Args:
        L: box side length.
        n_per_layer: number of electrons per layer (must be 6 for 3x2).

    Returns:
        R_up:   (n_per_layer, 2) array of upper-layer sites.
        R_down: (n_per_layer, 2) array of lower-layer sites.
    """
    assert n_per_layer == 6, "Centered-square lattice implemented for N=6 per layer (3x2 grid)"

    # 3 columns x 2 rows
    dx = L / 3.0
    dy = L / 2.0
    R_up = np.array([
        [ix * dx, iy * dy]
        for iy in range(2)
        for ix in range(3)
    ])  # shape (6, 2)

    # Stagger by half a unit cell in each direction
    shift_x = dx / 2.0   # = L/6
    shift_y = dy / 2.0   # = L/4
    R_down = (R_up + np.array([shift_x, shift_y])) % L

    return jnp.array(R_up), jnp.array(R_down)


def log_phi(r_xy: jnp.ndarray, R_xy: jnp.ndarray, ell_B: float = 1.0) -> jnp.ndarray:
    """
    Exact LLL coherent state log-wavefunction.

    phi(r, R) = exp[-(|r-R|^2)/(4 ell_B^2) + i(x R_y - y R_x)/(2 ell_B^2)]

    In the symmetric gauge A = (B/2)(-y, x), B = 1/ell_B^2, this is an exact
    lowest-Landau-level state with guiding center R = (R_x, R_y).

    The kinetic energy eigenvalue is: T phi = (1/2) phi  (hbar=ell_B=1 units).
    The |A|^2 ∝ r^2 divergence is cancelled exactly by the cross-term -i A.nabla.

    Args:
        r_xy: electron position (2,) with components (x, y).
        R_xy: lattice site (2,) with components (R_x, R_y).
        ell_B: magnetic length.

    Returns:
        Complex scalar: log phi(r, R).
    """
    x, y   = r_xy[0], r_xy[1]
    Rx, Ry = R_xy[0], R_xy[1]

    # Real part: Gaussian envelope
    real_part = -((x - Rx)**2 + (y - Ry)**2) / (4.0 * ell_B**2)

    # Imaginary part: Berry phase from symmetric gauge
    imag_part = (x * Ry - y * Rx) / (2.0 * ell_B**2)

    return real_part + 1.0j * imag_part


def make_log_psi_base(R_up: jnp.ndarray, R_down: jnp.ndarray, ell_B: float = 1.0):
    """
    Factory for the log base wavefunction: sum of log-determinants.

        log|psi_base| + i*phase_base =
            log det[phi(r_i^up, R_j^up)] + log det[phi(r_k^dn, R_l^dn)]

    Args:
        R_up:   (N_up, 2) upper-layer lattice sites.
        R_down: (N_down, 2) lower-layer lattice sites.
        ell_B:  magnetic length.

    Returns:
        log_psi_base_fn: callable (pos, spins) -> complex scalar
            pos: flat (N*2,) electron positions
            spins: (N,) spin array (+1 = up, -1 = down)
            returns complex log psi_base (log|psi| + i*phase)
    """
    N_up   = R_up.shape[0]
    N_down = R_down.shape[0]

    # vmapped coherent state for building the orbital matrix
    _log_phi_vmap_site = jax.vmap(log_phi, in_axes=(None, 0, None))  # over sites
    _log_phi_vmap_elec = jax.vmap(_log_phi_vmap_site, in_axes=(0, None, None))  # over electrons

    def log_psi_base_fn(pos: jnp.ndarray, spins: jnp.ndarray) -> jnp.ndarray:
        """
        Args:
            pos:   flat (N*2,) array.
            spins: (N,) spin array.

        Returns:
            Complex scalar: log psi_base.
        """
        pos_2d = jnp.reshape(pos, (-1, 2))  # (N, 2)

        # Split into up (spin +1) and down (spin -1) electrons
        # Use fixed indexing (first N_up are spin-up by construction)
        r_up   = pos_2d[:N_up, :]    # (N_up, 2)
        r_down = pos_2d[N_up:, :]   # (N_down, 2)

        # Build orbital matrices: M_up[i, j] = phi(r_i^up, R_j^up)
        log_M_up   = _log_phi_vmap_elec(r_up,   R_up,   ell_B)  # (N_up,   N_up,   complex)
        log_M_down = _log_phi_vmap_elec(r_down, R_down, ell_B)  # (N_down, N_down, complex)

        # Exponentiate to get orbital matrices (in float32 complex)
        # Factor out row maxima for numerical stability
        M_up   = jnp.exp(log_M_up)
        M_down = jnp.exp(log_M_down)

        # Log-determinant via jnp.linalg.slogdet
        sign_up,   logdet_up   = jnp.linalg.slogdet(M_up)
        sign_down, logdet_down = jnp.linalg.slogdet(M_down)

        # Total complex log psi = log|det_up| + log|det_down| + i*(phase_up + phase_down)
        log_psi = (logdet_up + logdet_down
                   + 1.0j * (jnp.angle(sign_up) + jnp.angle(sign_down)))
        return log_psi

    return log_psi_base_fn


def log_psi_base_learnable(pos: jnp.ndarray, spins: jnp.ndarray,
                           R_up: jnp.ndarray, R_down: jnp.ndarray,
                           ell_B: float = 1.0) -> jnp.ndarray:
    """Log base wavefunction with LEARNABLE lattice sites.

    Same physics as make_log_psi_base, but R_up and R_down are explicit
    arguments (not closure-captured), so JAX can differentiate through them.

    Args:
        pos:    flat (N*2,) electron positions.
        spins:  (N,) spin array.
        R_up:   (N_up, 2) upper-layer lattice sites (LEARNABLE).
        R_down: (N_down, 2) lower-layer lattice sites (LEARNABLE).
        ell_B:  magnetic length.

    Returns:
        Complex scalar: log psi_base.
    """
    N_up = R_up.shape[0]

    _log_phi_vmap_site = jax.vmap(log_phi, in_axes=(None, 0, None))
    _log_phi_vmap_elec = jax.vmap(_log_phi_vmap_site, in_axes=(0, None, None))

    pos_2d = jnp.reshape(pos, (-1, 2))
    r_up   = pos_2d[:N_up, :]
    r_down = pos_2d[N_up:, :]

    log_M_up   = _log_phi_vmap_elec(r_up,   R_up,   ell_B)
    log_M_down = _log_phi_vmap_elec(r_down, R_down, ell_B)

    M_up   = jnp.exp(log_M_up)
    M_down = jnp.exp(log_M_down)

    sign_up,   logdet_up   = jnp.linalg.slogdet(M_up)
    sign_down, logdet_down = jnp.linalg.slogdet(M_down)

    log_psi = (logdet_up + logdet_down
               + 1.0j * (jnp.angle(sign_up) + jnp.angle(sign_down)))
    return log_psi


def make_signed_base(R_up: jnp.ndarray, R_down: jnp.ndarray, ell_B: float = 1.0):
    """
    Returns a signed network compatible with the FermiNet interface:
        (phase, log|psi|) = signed_base(params, pos, spins, atoms, charges)

    params, atoms, charges are ignored (analytic wavefunction).

    Used to test the coherent state alone, or to compose with a NN residual.
    """
    log_psi_base_fn = make_log_psi_base(R_up, R_down, ell_B)

    def signed_base(params, pos, spins, atoms, charges):
        del params, atoms, charges  # unused for analytic backbone
        log_psi = log_psi_base_fn(pos, spins)
        phase   = jnp.angle(log_psi.imag + 0.0j) if jnp.iscomplex(log_psi) else 0.0
        phase   = log_psi.imag  # imaginary part IS the phase in log-space
        logabs  = log_psi.real
        return phase, logabs

    return signed_base


# ======================== Pre-built lattice for Phase III ========================
R_UP_PHASE3, R_DOWN_PHASE3 = make_centered_square_lattice(L_BOX, n_per_layer=6)

print(f"[bilayer_coherent_state] R_up  (Phase III):\n{np.array(R_UP_PHASE3)}")
print(f"[bilayer_coherent_state] R_down (Phase III):\n{np.array(R_DOWN_PHASE3)}")


# ======================== Phase V: Staggered Hexagonal ========================

def make_hex_box(n_per_layer: int, ell_B: float, nu: float, n_total: int = 12):
    """Compute hexagonal lattice constant `a` and square PBC box L.

    The total simulation area is fixed by the LLL filling:
        Area_total = N_total * 2*pi*ell_B^2 / nu
        L = sqrt(Area_total)    (square box)

    Each layer has N_per_layer electrons. The hexagonal lattice constant
    is set by: area per electron = L^2 / N_per_layer = a^2 * sqrt(3)/2
    =>  a = sqrt(2 * L^2 / (N_per_layer * sqrt(3)))

    Returns:
        a, L  (floats)
    """
    Area_total = n_total * 2.0 * math.pi * ell_B**2 / nu
    L  = math.sqrt(Area_total)
    S  = Area_total / n_per_layer   # area per electron in one layer
    a  = math.sqrt(2.0 * S / math.sqrt(3.0))
    return a, L


def make_staggered_hexagonal_sites(a: float, L: float, n_per_layer: int = 6):
    """Staggered hexagonal (Phase V) lattice sites in a square box.

    Upper layer: 2D triangular lattice (3 cols x 2 rows) in square box L x L.
        Row 0 (y=0):       (0, 0), (a, 0), (2a, 0)
        Row 1 (y=a√3/2):   (a/2, a√3/2), (3a/2, a√3/2), (5a/2, a√3/2)
    All coords taken mod L.

    Lower layer: shifted to the centroid of the upward-pointing triangle.
        Shift = (a/2, a/(2√3))
        R_down = (R_up + shift) mod L

    Args:
        a:  triangular lattice constant.
        L:  square box side length.
        n_per_layer: must be 6.

    Returns:
        R_up   (6, 2)  upper-layer sites
        R_down (6, 2)  lower-layer sites (staggered)
    """
    assert n_per_layer == 6, "Hexagonal lattice requires N=6 per layer (3x2)"
    s3 = math.sqrt(3.0)

    R_up = np.array([
        [0.0,        0.0],
        [a,          0.0],
        [2.0 * a,    0.0],
        [0.5 * a,    a * s3 / 2.0],
        [1.5 * a,    a * s3 / 2.0],
        [2.5 * a,    a * s3 / 2.0],
    ]) % L  # fold into [0, L)

    # Centroid of the upward-pointing triangle:
    # (0,0), (a,0), (a/2, a√3/2)  →  centroid = (a/2, a√3/6) = (a/2, a/(2√3))
    delta = np.array([a / 2.0, a / (2.0 * s3)])
    R_down = (R_up + delta) % L

    return jnp.array(R_up), jnp.array(R_down)


# Pre-build Phase V lattice (used by the Phase V config)
_a_hex, _L_hex = make_hex_box(N_UP, ELL_B, NU, n_total=N_ELEC)
R_UP_PHASE5, R_DOWN_PHASE5 = make_staggered_hexagonal_sites(
    _a_hex, _L_hex, n_per_layer=6)

# Phase V layer separation: D/a ~ 1.0  (deep in hexagonal regime)
D_LAYER_PHASE5 = 1.0 * _a_hex

a_hex  = _a_hex
Lx_hex = _L_hex
Ly_hex = _L_hex   # square box: Lx = Ly = L

print(f"\n[bilayer_coherent_state] === Phase V (Staggered Hexagonal) ===")
print(f"[bilayer_coherent_state] a_hex  = {_a_hex:.4f} ell_B")
print(f"[bilayer_coherent_state] L_hex  = {_L_hex:.4f} (square box)")
print(f"[bilayer_coherent_state] D_LAYER_PHASE5 = {D_LAYER_PHASE5:.4f} (D/a = {D_LAYER_PHASE5/_a_hex:.4f})")
print(f"[bilayer_coherent_state] R_up  (Phase V):\n{np.array(R_UP_PHASE5)}")
print(f"[bilayer_coherent_state] R_down (Phase V):\n{np.array(R_DOWN_PHASE5)}")
