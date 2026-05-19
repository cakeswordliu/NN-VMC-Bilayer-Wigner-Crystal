# Copyright (c) 2025 Max Geier and Khachatur Nazaryan, 
# Massachusetts Institute of Technology, MA, USA
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Contains:
- Ewald summation of Coulomb Hamiltonian in periodic boundary conditions.
- Triangular potential
- Disk Coulomb potential (direct 1/r, no PBC) for FQH systems.
- Bilayer Disk Coulomb potential (Delta=0 bilayer, spins encode layer).
- Magnetic kinetic energy: (-i nabla + A)^2 in symmetric gauge.
- L_z angular momentum observable.
- Local energy evaluation

See M Geier, K Nazaryan, T Zaklama, and L Fu, Phys. Rev. B 112, 045119
FQH extensions: Teng et al. (2025)
Bilayer WC: Narasimhan & Ho, Phys. Rev. B 52, 12291 (1995)
"""

import itertools
import math
from typing import Callable, Optional, Sequence, Tuple

import chex
from periodicwave import hamiltonian
from periodicwave import networks
import jax
import jax.numpy as jnp
import numpy as np

from periodicwave.utils import utils
import folx


def mic_distance(dx: jnp.ndarray, dy: jnp.ndarray, L: float):
  """Smooth Trigonometric Minimum Image Convention distance in 2D.

  Uses sin-based periodic mapping: dx_pbc = (L/pi)*sin(pi*dx/L).
  Infinitely differentiable, folx-compatible, no round() operator.
  """
  dx_pbc = (L / jnp.pi) * jnp.sin(jnp.pi * dx / L)
  dy_pbc = (L / jnp.pi) * jnp.sin(jnp.pi * dy / L)
  r_xy_pbc = jnp.sqrt(dx_pbc**2 + dy_pbc**2 + 1e-8)
  return dx_pbc, dy_pbc, r_xy_pbc

def make_triangular_potential(
    potential_lattice: jnp.ndarray,
    atoms: jnp.ndarray,
    charges: jnp.ndarray,
    potential_strength: float,
    phi: float
) -> Callable[[jnp.ndarray, jnp.ndarray], float]: #callable:
    """Creates a function to evaluate a triangular periodic potential."""
    del atoms, charges # unused
    a_M = potential_lattice[0, 0]  # Extract fixed moire period
    g1 = (4 * jnp.pi / (jnp.sqrt(3) * a_M)) * jnp.array([0, 1])
    g2 = (4 * jnp.pi / (jnp.sqrt(3) * a_M)) * jnp.array([jnp.sin(2 * jnp.pi / 3), jnp.cos(2 * jnp.pi / 3)])
    g3 = - (g1 + g2)
    Gs = [g1, g2, g3] # all three recip. vectors are related by 120 degree rotation
    print("make_triangular_potential: using [U, phi/pi] = " + str([potential_strength, phi / jnp.pi]))

    def potential(ae: jnp.ndarray):
      ae = jnp.reshape(ae, [-1, 2])
      return -2 * potential_strength * jnp.sum(jnp.array([
          jnp.cos(jnp.dot(aei, Gs[0]) + phi)
        + jnp.cos(jnp.dot(aei, Gs[1]) + phi)
        + jnp.cos(jnp.dot(aei, Gs[2]) + phi) for aei in ae]))
    return potential

def make_2DCoulomb_potential(
    lattice: jnp.ndarray,
    atoms: jnp.ndarray,
    charges: jnp.ndarray,
    truncation_limit: int = 5,
    interaction_energy_scale: float = 1.0,
) -> Callable[[jnp.ndarray, jnp.ndarray], float]:
  """Creates a function to evaluate infinite Coulomb sum for periodic lattice.
  A homogeneous charge background is subtracted, which is necessary because otherwise energies are infinite.
  The evaluation also contains the Madelung constant contribution, 
  i.e. the energy of particles from interaction with their own images in neighboring supercell.

    Args:
        lattice: Shape (2, 2). Matrix whose columns are the primitive lattice vectors.
        atoms: Shape (natoms, 2). Positions of the atoms.
        charges: Shape (natoms). Nuclear charges of the atoms.
        nspins: Tuple of the number of spin-up and spin-down electrons.
        truncation_limit: Integer. Half side length of square of nearest neighbours
        to primitive cell which are summed over in evaluation of Ewald sum.
        interaction_energy_scale: energy scale that multiplies the Coulomb interaction energy

    Returns:
        Callable with signature f(ae, ee, spins), where (ae, ee) are atom-electron and
        electron-electron displacement vectors respectively, and spins are electron spins,
        which evaluates the Coulomb sum for the periodic lattice via the Ewald method.
  """
  print("making 2DCoulomb potential with energy scale: " + str(interaction_energy_scale))
  del atoms, charges # unused
  rec = 2 * jnp.pi * jnp.linalg.inv(lattice)
  area = jnp.abs(jnp.linalg.det(lattice)) #area for 2D
  # the factor gamma tunes the width of the summands in real / reciprocal space
  # and this value is chosen to optimize the convergence trade-off between the
  # two sums. See CASINO QMC manual.
  gamma_factor = 2.8
  gamma = (gamma_factor / area**(1 / 2))**2  # Adjusted for 2D systems

  ordinals = sorted(range(-truncation_limit, truncation_limit + 1), key=abs)
  ordinals = jnp.array(list(itertools.product(ordinals, repeat=2)))  # Adjusted for 2D
  lat_vectors = jnp.einsum('kj,ij->ik', lattice, ordinals)
  rec_vectors = jnp.einsum('jk,ij->ik', rec, ordinals[1:])
  rec_vec_square = jnp.einsum('ij,ij->i', rec_vectors, rec_vectors)
  rec_vec_magnitude = jnp.sqrt(rec_vec_square) # |rec_vectors|
  lat_vec_norm = jnp.linalg.norm(lat_vectors[1:], axis=-1)

  def real_space_ewald(separation: jnp.ndarray):
      """Real-space Ewald potential between charges in 2D.
      """
      displacements = jnp.linalg.norm(separation - lat_vectors, axis=-1)  # |r - R|

      return jnp.sum(
          jax.scipy.special.erfc(gamma**0.5 * displacements) / displacements)

  def recp_space_ewald(separation: jnp.ndarray):
      """Reciprocal-space Ewald potential between charges in 2D.
      """
      # phase = jnp.exp(1.0j * jnp.dot(rec_vectors, separation))
      phase = jnp.cos(jnp.dot(rec_vectors, separation))

      factor = jax.scipy.special.erfc(rec_vec_magnitude / (2 * gamma**0.5) )
      return (2 * jnp.pi / area) * jnp.sum( phase * factor / rec_vec_magnitude)

  def ewald_sum(separation: jnp.ndarray):
      """Combined real and reciprocal space Ewald potential in 2D.
      """
      return real_space_ewald(separation) + recp_space_ewald(separation)
      
  # Compute Madelung constant components
  # Real-space part
  madelung_real = jnp.sum(
      jax.scipy.special.erfc(gamma**0.5 * lat_vec_norm) / lat_vec_norm
  )

  # q = 0 contribution of the real-space part, see discussion around eq. (A8) in Geier PRB 112, 045119 (2025)
  phi_S_q0 = (2 * jnp.pi) / area / gamma**0.5 / jnp.pi**0.5

  # Reciprocal-space part
  xi_L_0 = 2 * gamma**0.5 / jnp.pi**0.5
  madelung_recip = - 0*(2 * jnp.pi / area) * (1 / (gamma**0.5 * jnp.pi**0.5)) + \
      (2 * jnp.pi / area) * jnp.sum(
          jax.scipy.special.erfc(rec_vec_magnitude / (2 * gamma**0.5)) / rec_vec_magnitude
      ) - xi_L_0

  # Total Madelung constant
  madelung_const = madelung_real + madelung_recip

  batch_ewald_sum = jax.vmap(ewald_sum, in_axes=(0,))

  def electron_electron_potential(ee: jnp.ndarray):
      """Evaluates periodic electron-electron potential with charges.

      We always include neutralizing background term for homogeneous electron gas.
      """
      nelec = ee.shape[0]
      ee = jnp.reshape(ee, [-1, 2])
      ewald = batch_ewald_sum(ee)
      ewald = jnp.reshape(ewald, [nelec, nelec])
      # Set diagonal elements to zero (self-interaction)
      ewald = ewald.at[jnp.diag_indices(nelec)].set(0.0)

      # Add Madelung constant term: (1/2) * N * q_i^2 * Madelung_const
      # Since q_i^2 = 1, this simplifies to (1/2) * N * Madelung_const
      potential = 0.5 * jnp.sum(ewald) + 0.5 * nelec * madelung_const - 0.5 * nelec**2 * phi_S_q0
      return potential

  def potential(ae: jnp.ndarray, ee: jnp.ndarray):
    """Accumulates atom-electron, atom-atom, and electron-electron potential."""
    # Reduce vectors into first unit cell
    del ae # for HEG calculations, there are no atoms
    phase_ee = jnp.einsum('il,jkl->jki', rec / (2 * jnp.pi), ee)
    phase_prim_ee = (phase_ee + 0.5)  % 1 - 0.5
    prim_ee = jnp.einsum('il,jkl->jki', lattice, phase_prim_ee)
    return interaction_energy_scale * jnp.real(
        electron_electron_potential(prim_ee)
    )

  return potential

# ---------------------------------------------------------------------------
# Bilayer Ewald Coulomb potential (PBC) for bilayer Wigner crystal
# ---------------------------------------------------------------------------

def make_bilayer_2DCoulomb_potential(
    lattice: jnp.ndarray,
    atoms: jnp.ndarray,
    charges: jnp.ndarray,
    d_layer: float,
    truncation_limit: int = 5,
    interaction_energy_scale: float = 1.0,
) -> Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], float]:
  """Ewald summation for bilayer: real-space uses 3D distance for inter-layer.

  Same-layer pairs: r = |r_xy|          (standard 2D Ewald)
  Inter-layer pairs: r = sqrt(r_xy^2 + d_layer^2)  (3D Coulomb)

  The reciprocal-space term is kept as the 2D form (approximate; exact in the
  limit d_layer << L).  The Madelung constant is unchanged since self-images
  are always in the same layer.

  Args:
      lattice: Shape (2, 2). Primitive lattice vectors.
      d_layer: Layer separation distance.
      truncation_limit: Ewald real/reciprocal space truncation.
      interaction_energy_scale: Multiplicative factor for the Coulomb energy.

  Returns:
      Callable (ae, ee, spins) -> float.
  """
  print(f"making bilayer 2DCoulomb potential: d_layer={d_layer}, "
        f"energy_scale={interaction_energy_scale}")
  del atoms, charges

  rec = 2 * jnp.pi * jnp.linalg.inv(lattice)
  area = jnp.abs(jnp.linalg.det(lattice))
  gamma_factor = 2.8
  gamma = (gamma_factor / area**(1 / 2))**2

  ordinals = sorted(range(-truncation_limit, truncation_limit + 1), key=abs)
  ordinals = jnp.array(list(itertools.product(ordinals, repeat=2)))
  lat_vectors = jnp.einsum('kj,ij->ik', lattice, ordinals)
  rec_vectors = jnp.einsum('jk,ij->ik', rec, ordinals[1:])
  rec_vec_square = jnp.einsum('ij,ij->i', rec_vectors, rec_vectors)
  rec_vec_magnitude = jnp.sqrt(rec_vec_square)
  lat_vec_norm = jnp.linalg.norm(lat_vectors[1:], axis=-1)

  def real_space_ewald_3d(separation: jnp.ndarray, dz2: jnp.ndarray):
    """Real-space Ewald with 3D distance: r = sqrt(r_xy^2 + dz^2)."""
    disp_xy = jnp.linalg.norm(separation - lat_vectors, axis=-1)
    disp_3d = jnp.sqrt(disp_xy**2 + dz2)
    return jnp.sum(
        jax.scipy.special.erfc(gamma**0.5 * disp_3d) / disp_3d)

  def recp_space_ewald(separation: jnp.ndarray):
    """Reciprocal-space Ewald (2D approximation, ignores d_layer)."""
    phase = jnp.cos(jnp.dot(rec_vectors, separation))
    factor = jax.scipy.special.erfc(rec_vec_magnitude / (2 * gamma**0.5))
    return (2 * jnp.pi / area) * jnp.sum(phase * factor / rec_vec_magnitude)

  def ewald_sum_3d(separation: jnp.ndarray, dz2: jnp.ndarray):
    return real_space_ewald_3d(separation, dz2) + recp_space_ewald(separation)

  # Madelung constant (same-layer self-images only, dz=0)
  madelung_real = jnp.sum(
      jax.scipy.special.erfc(gamma**0.5 * lat_vec_norm) / lat_vec_norm)
  phi_S_q0 = (2 * jnp.pi) / area / gamma**0.5 / jnp.pi**0.5
  xi_L_0 = 2 * gamma**0.5 / jnp.pi**0.5
  madelung_recip = (
      (2 * jnp.pi / area) * jnp.sum(
          jax.scipy.special.erfc(rec_vec_magnitude / (2 * gamma**0.5))
          / rec_vec_magnitude)
      - xi_L_0)
  madelung_const = madelung_real + madelung_recip

  batch_ewald_3d = jax.vmap(ewald_sum_3d, in_axes=(0, 0))

  def electron_electron_potential(ee: jnp.ndarray, spins: jnp.ndarray):
    nelec = ee.shape[0]
    # Build dz^2 matrix: 0 for same-layer, d_layer^2 for inter-layer
    same_layer = (spins[:, None] == spins[None, :])
    dz2_matrix = jnp.where(same_layer, 0.0, d_layer**2)

    ee_flat = jnp.reshape(ee, [-1, 2])
    dz2_flat = dz2_matrix.reshape(-1)

    ewald = batch_ewald_3d(ee_flat, dz2_flat)
    ewald = jnp.reshape(ewald, [nelec, nelec])
    ewald = ewald.at[jnp.diag_indices(nelec)].set(0.0)

    return (0.5 * jnp.sum(ewald)
            + 0.5 * nelec * madelung_const
            - 0.5 * nelec**2 * phi_S_q0)

  def potential(ae: jnp.ndarray, ee: jnp.ndarray, spins: jnp.ndarray):
    del ae
    # Fold displacements into first unit cell
    phase_ee = jnp.einsum('il,jkl->jki', rec / (2 * jnp.pi), ee)
    phase_prim_ee = (phase_ee + 0.5) % 1 - 0.5
    prim_ee = jnp.einsum('il,jkl->jki', lattice, phase_prim_ee)
    return interaction_energy_scale * jnp.real(
        electron_electron_potential(prim_ee, spins))

  return potential


# ---------------------------------------------------------------------------
# Bilayer MIC Coulomb (Trig Smooth MIC, no Ewald, no disk confining)
# ---------------------------------------------------------------------------

def make_bilayer_mic_coulomb_potential(
    n_elec: int,
    d_layer: float,
    L_box: float,
    epsilon: float = 1.0,
    softening_eps: float = 1e-5,
) -> Callable[[jnp.ndarray, jnp.ndarray], float]:
  """Bilayer Coulomb using trigonometric smooth MIC (no Ewald, no disk).

  Uses mic_distance for periodic wrapping of pairwise separations.
  Inter-layer pairs use 3D distance: r = sqrt(r_xy_mic^2 + d_layer^2).
  A uniform neutralizing background energy is included as a constant.

  Args:
    n_elec: Total number of electrons.
    d_layer: Layer separation.
    L_box: Side length of square simulation box.
    epsilon: Dielectric constant.
    softening_eps: Coulomb softening for numerical stability.
  """
  area = L_box**2
  n_density = n_elec / area
  # Jellium background: E_bg = -(pi * n * N) / epsilon for 2D
  # This is a constant shift; doesn't affect optimization dynamics
  V_background = -jnp.pi * n_density * n_elec / epsilon

  print(f"make_bilayer_mic_coulomb_potential: N={n_elec}, d_layer={d_layer}, "
        f"L_box={L_box}, eps={epsilon}, V_bg={float(V_background):.4f}")

  def potential(positions: jnp.ndarray, spins: jnp.ndarray) -> jnp.ndarray:
    pos_2d = jnp.reshape(positions, (-1, 2))
    n = pos_2d.shape[0]

    i_idx, j_idx = jnp.triu_indices(n, k=1)
    diff = pos_2d[i_idx] - pos_2d[j_idx]

    # Trig smooth MIC
    dx_pbc, dy_pbc, _ = mic_distance(diff[:, 0], diff[:, 1], L_box)
    r2_xy = dx_pbc**2 + dy_pbc**2

    # Inter-layer 3D distance
    same_layer = (spins[i_idx] == spins[j_idx])
    dz2 = jnp.where(same_layer, 0.0, d_layer**2)

    r_ij = jnp.sqrt(r2_xy + dz2 + softening_eps)
    V_ee = jnp.sum(1.0 / (epsilon * r_ij))

    return V_ee + V_background

  return potential


# ---------------------------------------------------------------------------
# Disk Coulomb potential (open boundary, no PBC) for FQH systems
# ---------------------------------------------------------------------------

def make_disk_coulomb_potential(
    n_elec: int,
    epsilon: float = 1.0,
    nu: float = 1.0 / 3.0,
    ell_B: float = 1.0,
    disk_sep: float = 0.1,
    softening_eps: float = 0.0,
) -> Callable[[jnp.ndarray], float]:
  """Direct 1/r Coulomb + disk confining potential for FQH on a disk.

  H_pot = sum_{i<j} 1/(epsilon * r_ij) + sum_j V_c(|r_j|) + V_bg

  Args:
    n_elec: Number of electrons.
    epsilon: Dielectric constant.
    nu: Filling fraction (1/3 for Laughlin).
    ell_B: Magnetic length.
    disk_sep: Disk-plane separation in units of ell_B.
    softening_eps: Coulomb softening: V_ee = 1/sqrt(r^2 + softening_eps).
      Set > 0 to suppress variance from near-collisions during early VMC.
  """
  disk_radius = ell_B * math.sqrt(2 * n_elec / nu)
  d = disk_sep * ell_B
  V_background = 8 * n_elec**2 / (3 * math.pi * epsilon * disk_radius)

  # Precompute V_c(r) on a radial grid via the identity:
  #   int_0^{2pi} dtheta / sqrt(d^2 + r^2 + r'^2 - 2rr'cos(theta))
  #     = 4 K(m) / sqrt(d^2 + (r+r')^2),   m = 4rr'/(d^2+(r+r')^2)
  n_grid, n_quad = 10000, 500
  r_max = 15.0 * disk_radius
  r_grid = jnp.linspace(0, r_max, n_grid)
  rp = jnp.linspace(0, disk_radius, n_quad)

  r_ = r_grid[:, None]
  rp_ = rp[None, :]
  denom_sq = d**2 + (r_ + rp_)**2
  m = jnp.clip(4.0 * r_ * rp_ / denom_sq, a_max=1.0 - 1e-12)

  # AGM-based complete elliptic integral K(m)
  a = jnp.ones_like(m)
  b = jnp.sqrt(1.0 - m)
  for _ in range(14):
    a, b = (a + b) / 2.0, jnp.sqrt(a * b)
  K_vals = jnp.pi / (2.0 * a)

  integrand = 4.0 * rp_ * K_vals / jnp.sqrt(denom_sq)
  Vc_grid = -(n_elec / (epsilon * jnp.pi * disk_radius**2)) * jnp.trapezoid(
      integrand, rp, axis=1)

  def _disk_potential_interp(r: jnp.ndarray) -> jnp.ndarray:
    """Interpolate precomputed V_c(r); point-charge for r > r_max."""
    r_clamped = jnp.clip(r, a_min=0.0, a_max=r_max)
    idx = jnp.searchsorted(r_grid, r_clamped)
    idx = jnp.clip(idx, a_min=1, a_max=n_grid - 1)
    r0, r1 = r_grid[idx - 1], r_grid[idx]
    v0, v1 = Vc_grid[idx - 1], Vc_grid[idx]
    t = (r_clamped - r0) / (r1 - r0 + 1e-12)
    Vc_interp = v0 + t * (v1 - v0)
    Vc_far = -n_elec / (epsilon * jnp.sqrt(d**2 + r**2))
    return jnp.where(r <= r_max, Vc_interp, Vc_far)

  print(f"make_disk_coulomb_potential: N={n_elec}, eps={epsilon}, "
        f"nu={nu}, ell_B={ell_B}, disk_sep={disk_sep}, "
        f"softening_eps={softening_eps}")

  def potential(positions: jnp.ndarray) -> jnp.ndarray:
    """Evaluate V_ee + V_conf + V_bg from flat positions (N*2,)."""
    pos_2d = jnp.reshape(positions, (-1, 2))
    n = pos_2d.shape[0]
    _reg = 1e-8  # tiny regularizer for disk potential interpolation

    # Electron-electron Coulomb: sum_{i<j} 1/(epsilon * sqrt(r_ij^2 + softening))
    i_idx, j_idx = jnp.triu_indices(n, k=1)
    diff = pos_2d[i_idx] - pos_2d[j_idx]
    r_ij = jnp.sqrt(jnp.sum(diff**2, axis=-1) + softening_eps + _reg)
    V_ee = jnp.sum(1.0 / (epsilon * r_ij))

    # Disk confining potential
    r = jnp.sqrt(jnp.sum(pos_2d**2, axis=-1) + _reg)
    V_conf = jnp.sum(_disk_potential_interp(r))

    return V_ee + V_conf + V_background

  return potential


# ---------------------------------------------------------------------------
# Bilayer Disk Coulomb potential (Delta=0, spins encode layer)
# ---------------------------------------------------------------------------

def make_bilayer_disk_coulomb_potential(
    n_elec: int,
    d_layer: float,
    epsilon: float = 1.0,
    nu: float = 1.0 / 3.0,
    ell_B: float = 1.0,
    disk_sep: float = 0.1,
    softening_eps: float = 0.0,
    mic_box_L: float = 0.0,
) -> Callable[[jnp.ndarray, jnp.ndarray], float]:
  """Direct 1/r Coulomb + disk confining potential for a bilayer FQH system.

  Electrons live in 2D (x,y) but interact via 3D Coulomb:
    r_ij = sqrt(dx^2 + dy^2 + dz^2)
  where dz = 0 for intra-layer pairs (same spin) and dz = d_layer for
  inter-layer pairs (opposite spin).  Zero tunneling (Delta=0).

  Args:
    n_elec: Total number of electrons (N_up + N_down).
    d_layer: Layer separation distance (in units of ell_B).
    epsilon: Dielectric constant.
    nu: Filling fraction per layer.
    ell_B: Magnetic length.
    disk_sep: Disk-plane separation for confining potential, in units of ell_B.
    softening_eps: Coulomb softening for stability during early VMC.
  """
  disk_radius = ell_B * math.sqrt(2 * n_elec / nu)
  d_conf = disk_sep * ell_B
  V_background = 8 * n_elec**2 / (3 * math.pi * epsilon * disk_radius)

  # Precompute confining potential V_c(r) on a radial grid (same as single-layer)
  n_grid, n_quad = 10000, 500
  r_max = 15.0 * disk_radius
  r_grid = jnp.linspace(0, r_max, n_grid)
  rp = jnp.linspace(0, disk_radius, n_quad)

  r_ = r_grid[:, None]
  rp_ = rp[None, :]
  denom_sq = d_conf**2 + (r_ + rp_)**2
  m = jnp.clip(4.0 * r_ * rp_ / denom_sq, a_max=1.0 - 1e-12)

  a = jnp.ones_like(m)
  b = jnp.sqrt(1.0 - m)
  for _ in range(14):
    a, b = (a + b) / 2.0, jnp.sqrt(a * b)
  K_vals = jnp.pi / (2.0 * a)

  integrand = 4.0 * rp_ * K_vals / jnp.sqrt(denom_sq)
  Vc_grid = -(n_elec / (epsilon * jnp.pi * disk_radius**2)) * jnp.trapezoid(
      integrand, rp, axis=1)

  def _disk_potential_interp(r: jnp.ndarray) -> jnp.ndarray:
    r_clamped = jnp.clip(r, a_min=0.0, a_max=r_max)
    idx = jnp.searchsorted(r_grid, r_clamped)
    idx = jnp.clip(idx, a_min=1, a_max=n_grid - 1)
    r0, r1 = r_grid[idx - 1], r_grid[idx]
    v0, v1 = Vc_grid[idx - 1], Vc_grid[idx]
    t = (r_clamped - r0) / (r1 - r0 + 1e-12)
    Vc_interp = v0 + t * (v1 - v0)
    Vc_far = -n_elec / (epsilon * jnp.sqrt(d_conf**2 + r**2))
    return jnp.where(r <= r_max, Vc_interp, Vc_far)

  print(f"make_bilayer_disk_coulomb_potential: N={n_elec}, d_layer={d_layer}, "
        f"eps={epsilon}, nu={nu}, ell_B={ell_B}, disk_sep={disk_sep}, "
        f"softening_eps={softening_eps}, mic_box_L={mic_box_L}")

  def potential(positions: jnp.ndarray, spins: jnp.ndarray) -> jnp.ndarray:
    """Evaluate bilayer V_ee + V_conf + V_bg.

    Args:
      positions: Flat array of shape (N*2,).
      spins: Array of shape (N,) with +1 (upper layer) or -1 (lower layer).
    """
    pos_2d = jnp.reshape(positions, (-1, 2))
    n = pos_2d.shape[0]
    _reg = 1e-8

    # Pairwise 2D displacements for i<j
    i_idx, j_idx = jnp.triu_indices(n, k=1)
    diff = pos_2d[i_idx] - pos_2d[j_idx]

    # Apply Minimum Image Convention if mic_box_L > 0
    if mic_box_L > 0.0:
      dx_pbc, dy_pbc, r_xy = mic_distance(diff[:, 0], diff[:, 1], mic_box_L)
      r2_xy = r_xy**2  # already has 1e-8 inside mic_distance
    else:
      r2_xy = jnp.sum(diff**2, axis=-1)

    # Layer-dependent dz: 0 for same spin (intra-layer), d_layer for opposite
    spin_i = spins[i_idx]
    spin_j = spins[j_idx]
    same_layer = (spin_i == spin_j)
    dz2 = jnp.where(same_layer, 0.0, d_layer**2)

    # 3D Coulomb distance
    r_ij = jnp.sqrt(r2_xy + dz2 + softening_eps + _reg)
    V_ee = jnp.sum(1.0 / (epsilon * r_ij))

    # Disk confining potential (same for all electrons, 2D radial distance)
    r = jnp.sqrt(jnp.sum(pos_2d**2, axis=-1) + _reg)
    V_conf = jnp.sum(_disk_potential_interp(r))

    return V_ee + V_conf + V_background

  return potential

def make_local_Lz(
    f: networks.FermiNetLike,
    complex_output: bool = True,
) -> Callable:
  """Creates L_z = sum_j (-i x_j d/dy_j + i y_j d/dx_j) local estimator.

  Args:
    f: Wavefunction returning (phase, log|psi|).
    complex_output: Must be True for magnetic systems.

  Returns:
    Callable (params, data) -> scalar (complex, imag part averages to zero).
  """
  phase_f = utils.select_output(f, 0)
  logabs_f = utils.select_output(f, 1)

  def local_Lz(params, data):
    pos = data.positions

    grad_L = jax.grad(logabs_f, argnums=1)(
        params, pos, data.spins, data.atoms, data.charges)
    if complex_output:
      grad_P = jax.grad(phase_f, argnums=1)(
          params, pos, data.spins, data.atoms, data.charges)
      grad_log = grad_L + 1.j * grad_P
    else:
      grad_log = grad_L

    pos_2d = jnp.reshape(pos, (-1, 2))
    grad_2d = jnp.reshape(grad_log, (-1, 2))

    x = pos_2d[:, 0]
    y = pos_2d[:, 1]
    d_dx = grad_2d[:, 0]
    d_dy = grad_2d[:, 1]

    # L_z = sum_j (-i x_j d(log psi)/dy_j + i y_j d(log psi)/dx_j)
    return jnp.sum(-1.j * x * d_dy + 1.j * y * d_dx)

  return local_Lz


def local_energy(
    f: networks.FermiNetLike,
    charges: jnp.ndarray,
    nspins: Sequence[int],
    use_scan: bool = False,
    complex_output: bool = False,
    lattice: Optional[jnp.ndarray] = None,
    convergence_radius: int = 5,
    potential_type = 'Coulomb',
    potential_kwargs = {},
    kinetic_kwargs = {},
) -> hamiltonian.LocalEnergy:
  """Creates the local energy function.

  Supports PBC (Ewald) and open-boundary (Disk) geometries, with optional
  magnetic field in symmetric gauge.

  Args:
    f: Callable which returns the sign and log of the magnitude of the
      wavefunction given the network parameters and configurations data.
    charges: Shape (natoms). Nuclear charges of the atoms.
    nspins: Number of particles of each spin.
    use_scan: Whether to use a `lax.scan` for computing the laplacian.
    complex_output: Set to True if complex-valued wavefunctions are used.
    lattice: Shape (ndim, ndim). Matrix of lattice vectors.
    convergence_radius: int. Radius of cluster summed over by Ewald sums.
    potential_type: One of 'Coulomb', 'CoulombMoire', 'DiskCoulomb'.
    potential_kwargs: Additional potential parameters.
    kinetic_kwargs: Must contain 'laplacian_method'. May contain
      'magnetic_field' (= B = 1/ell_B^2) for FQH magnetic Hamiltonian.

  Returns:
    Callable with signature e_l(params, key, data) which evaluates the local
    energy of the wavefunction.
  """
  print("Using customized local_energy from pbc.hamiltonian ")
  del nspins

  # --- Magnetic field setup ---
  magnetic_field = kinetic_kwargs.get('magnetic_field', 0.0)
  gauge_screening_Rc = kinetic_kwargs.get('gauge_screening_Rc', 0.0)
  if magnetic_field > 0.0:
    assert complex_output, (
        "Magnetic kinetic energy requires complex_output=True")
    print(f"local_energy: magnetic field B = {magnetic_field}")
    if gauge_screening_Rc > 0.0:
      print(f"local_energy: screened gauge potential, R_c = {gauge_screening_Rc}")

  def _compute_A(pos_flat, half_B_val):
    """Compute (possibly screened) vector potential A for each electron."""
    pos_2d = jnp.reshape(pos_flat, (-1, 2))
    A_raw = jnp.stack([-half_B_val * pos_2d[:, 1],
                        half_B_val * pos_2d[:, 0]], axis=-1)
    if gauge_screening_Rc > 0.0:
      r_sq = jnp.sum(pos_2d**2, axis=-1, keepdims=True)
      damping = 1.0 / jnp.sqrt(1.0 + r_sq / gauge_screening_Rc**2)
      A_raw = A_raw * damping
    return A_raw.reshape(-1)

  # --- Kinetic energy ---
  if kinetic_kwargs['laplacian_method'] in {'default'}:
    print("local_energy, using laplacian_method: " + kinetic_kwargs['laplacian_method'])
    if lattice is not None:
      ke_base = hamiltonian.local_kinetic_energy(f, use_scan=use_scan,
                                                 complex_output=complex_output,
                                                 laplacian_method=kinetic_kwargs['laplacian_method'])
    else:
      ke_base = hamiltonian.local_kinetic_energy(f, use_scan=use_scan,
                                                 complex_output=complex_output,
                                                 laplacian_method=kinetic_kwargs['laplacian_method'])

    if magnetic_field > 0.0:
      # Wrap base KE to add gauge terms via separate grad calls
      phase_f = utils.select_output(f, 0)
      logabs_f = utils.select_output(f, 1)
      half_B = 0.5 * magnetic_field

      def ke(params, data):
        # Standard KE: -1/2 (laplacian + grad^2) with complex corrections
        result = ke_base(params, data)

        # Gradients for gauge coupling (already computed inside ke_base,
        # but we need them explicitly here)
        pos = data.positions
        grad_L = jax.grad(logabs_f, argnums=1)(
            params, pos, data.spins, data.atoms, data.charges)
        grad_P = jax.grad(phase_f, argnums=1)(
            params, pos, data.spins, data.atoms, data.charges)

        # A_j = (B/2)(-y_j, x_j) in symmetric gauge, with optional screening
        A_flat = _compute_A(pos, half_B)

        # Gauge coupling: (1/2) * (-2i) A . grad(log psi)
        # = -i A.(grad_L + i grad_P) = -i A.grad_L + A.grad_P
        A_dot_gradL = jnp.sum(A_flat * grad_L)
        A_dot_gradP = jnp.sum(A_flat * grad_P)
        result += -1.j * A_dot_gradL + A_dot_gradP

        # Diamagnetic: (1/2)|A|^2
        result += 0.5 * jnp.sum(A_flat**2)
        return result
    else:
      ke = ke_base

  elif kinetic_kwargs['laplacian_method'] in {'folx'}:
    print("local_energy, using folx with complex_output: " + str(complex_output))

    if complex_output and magnetic_field > 0.0:
      half_B = 0.5 * magnetic_field
      def ke(params, data):
        f_closure = lambda x: f(params, x, data.spins, data.atoms, data.charges)
        f_wrapped = folx.forward_laplacian(f_closure, sparsity_threshold=0)
        output = f_wrapped(data.positions)

        grad_L = output[1].jacobian.dense_array  # d(log|psi|)/d(pos)
        grad_P = output[0].jacobian.dense_array  # d(phase)/d(pos)

        # Standard complex KE: -1/2 (nabla^2 log psi + (nabla log psi)^2)
        result = -(output[1].laplacian + jnp.sum(grad_L**2)) / 2
        result -= 0.5j * output[0].laplacian
        result += 0.5 * jnp.sum(grad_P**2)
        result -= 1.j * jnp.sum(grad_P * grad_L)

        # Gauge coupling: (1/2)(-2i) A . (grad_L + i grad_P)
        # = -i A.grad_L + A.grad_P
        A_flat = _compute_A(data.positions, half_B)

        A_dot_gradL = jnp.sum(A_flat * grad_L)
        A_dot_gradP = jnp.sum(A_flat * grad_P)
        result += -1.j * A_dot_gradL + A_dot_gradP

        # Diamagnetic: (1/2)|A|^2
        result += 0.5 * jnp.sum(A_flat**2)
        return result

    elif complex_output:
      def ke(params, data):
        f_closure = lambda x: f(params, x, data.spins, data.atoms, data.charges)
        f_wrapped = folx.forward_laplacian(f_closure, sparsity_threshold=0)
        output = f_wrapped(data.positions)
        result = - (output[1].laplacian +
                    jnp.sum(output[1].jacobian.dense_array ** 2)) / 2
        result -= 0.5j * output[0].laplacian
        result += 0.5 * jnp.sum(output[0].jacobian.dense_array ** 2)
        result -= 1.j * jnp.sum(output[0].jacobian.dense_array *
                                output[1].jacobian.dense_array)
        return jnp.real(result)

    else:
      def ke(params, data):
        f_closure = lambda x: f(params, x, data.spins, data.atoms, data.charges)
        f_wrapped = folx.forward_laplacian(f_closure, sparsity_threshold=0)
        output = f_wrapped(data.positions)
        result = - (output[1].laplacian +
                    jnp.sum(output[1].jacobian.dense_array ** 2)) / 2
        return result

  # --- Potential energy ---
  if potential_type in {'Coulomb', 'CoulombMoire'}:
    assert lattice is not None, (
        "pbc.hamiltonian.local_energy requires lattice for Coulomb/CoulombMoire")
    if 'interaction_energy_scale' in potential_kwargs:
      interaction_energy_scale = potential_kwargs['interaction_energy_scale']
    else:
      interaction_energy_scale = 1.0

    potential_energy = make_2DCoulomb_potential(
      lattice, jnp.array([0.0]), charges, convergence_radius, interaction_energy_scale
    )

  elif potential_type == 'DiskCoulomb':
    disk_potential = make_disk_coulomb_potential(
        n_elec=potential_kwargs['n_elec'],
        epsilon=potential_kwargs.get('epsilon', 1.0),
        nu=potential_kwargs.get('nu', 1.0 / 3.0),
        ell_B=potential_kwargs.get('ell_B', 1.0),
        disk_sep=potential_kwargs.get('disk_sep', 0.1),
        softening_eps=potential_kwargs.get('softening_eps', 0.0),
    )

  elif potential_type == 'BilayerDiskCoulomb':
    bilayer_potential = make_bilayer_disk_coulomb_potential(
        n_elec=potential_kwargs['n_elec'],
        d_layer=potential_kwargs['d_layer'],
        epsilon=potential_kwargs.get('epsilon', 1.0),
        nu=potential_kwargs.get('nu', 1.0 / 3.0),
        ell_B=potential_kwargs.get('ell_B', 1.0),
        disk_sep=potential_kwargs.get('disk_sep', 0.1),
        softening_eps=potential_kwargs.get('softening_eps', 0.0),
        mic_box_L=potential_kwargs.get('mic_box_L', 0.0),
    )

  elif potential_type == 'BilayerMICCoulomb':
    bilayer_mic_potential = make_bilayer_mic_coulomb_potential(
        n_elec=potential_kwargs['n_elec'],
        d_layer=potential_kwargs['d_layer'],
        L_box=potential_kwargs['L_box'],
        epsilon=potential_kwargs.get('epsilon', 1.0),
        softening_eps=potential_kwargs.get('softening_eps', 1e-5),
    )

  elif potential_type == 'BilayerCoulomb':
    assert lattice is not None, (
        "pbc.hamiltonian.local_energy requires lattice for BilayerCoulomb")
    bilayer_pbc_potential = make_bilayer_2DCoulomb_potential(
        lattice, jnp.array([0.0]), charges,
        d_layer=potential_kwargs['d_layer'],
        truncation_limit=convergence_radius,
        interaction_energy_scale=potential_kwargs.get(
            'interaction_energy_scale', 1.0),
    )

  elif potential_type == 'NoneMoire':
    pass
  else:
     raise NotImplementedError(f"pbc.local_energy: potential_type "
                               f"'{potential_type}' not implemented.")

  # --- Assemble local energy ---
  if potential_type in {'Coulomb'}:
    def _e_l(
        params: networks.ParamTree, key: chex.PRNGKey, data: networks.FermiNetData
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
      del key
      ae, ee, _, _ = networks.construct_input_features(
          data.positions, data.atoms, ndim=2)
      potential = potential_energy(ae, ee)
      kinetic = ke(params, data)
      return potential + kinetic, None

  elif potential_type in {'CoulombMoire'}:
    moire_potential_energy = make_triangular_potential(
        potential_kwargs['moire_lattice_vectors'],
        jnp.array([0.0]), charges,
        potential_kwargs['moire_potential_strength'],
        potential_kwargs['moire_potential_phi'])

    def _e_l(
        params: networks.ParamTree, key: chex.PRNGKey, data: networks.FermiNetData
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
      del key
      ae, ee, _, _ = networks.construct_input_features(
          data.positions, data.atoms, ndim=2)
      potential = potential_energy(ae, ee)
      kinetic = ke(params, data)
      moire_potential = moire_potential_energy(ae)
      return potential + kinetic + moire_potential, None

  elif potential_type == 'DiskCoulomb':
    def _e_l(
        params: networks.ParamTree, key: chex.PRNGKey, data: networks.FermiNetData
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
      del key
      potential = disk_potential(data.positions)
      kinetic = ke(params, data)
      return potential + kinetic, None

  elif potential_type == 'BilayerDiskCoulomb':
    def _e_l(
        params: networks.ParamTree, key: chex.PRNGKey, data: networks.FermiNetData
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
      del key
      potential = bilayer_potential(data.positions, data.spins)
      kinetic = ke(params, data)
      return potential + kinetic, None

  elif potential_type == 'BilayerMICCoulomb':
    def _e_l(
        params: networks.ParamTree, key: chex.PRNGKey, data: networks.FermiNetData
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
      del key
      potential = bilayer_mic_potential(data.positions, data.spins)
      kinetic = ke(params, data)
      return potential + kinetic, None

  elif potential_type == 'BilayerCoulomb':
    def _e_l(
        params: networks.ParamTree, key: chex.PRNGKey, data: networks.FermiNetData
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
      del key
      ae, ee, _, _ = networks.construct_input_features(
          data.positions, data.atoms, ndim=2)
      potential = bilayer_pbc_potential(ae, ee, data.spins)
      kinetic = ke(params, data)
      return potential + kinetic, None

  return _e_l
