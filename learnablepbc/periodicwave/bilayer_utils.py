"""
Target wavefunctions for bilayer Wigner crystal pretraining.

Provides classical crystal ansätze as pretraining targets for the
neural network, following the philosophy of Valenti et al. (2025)
Appendix E.1.b: pretrain to a localized crystal structure before VMC.
"""

import jax
import jax.numpy as jnp
import numpy as np


def make_centered_square_sites(r_crystal: float):
  """Return classical lattice sites for the centered square (Phase III).

  Upper layer: 4 electrons at corners of a square (angles 0, 90, 180, 270).
  Lower layer: 4 electrons at corners of a rotated square (angles 45, 135, 225, 315).
  When overlaid, this forms the centered square lattice.

  Args:
    r_crystal: Radius of the circle on which the square vertices sit.

  Returns:
    R_up: (4, 2) array of upper-layer sites.
    R_down: (4, 2) array of lower-layer sites.
  """
  angles_up = np.array([0, np.pi / 2, np.pi, 3 * np.pi / 2])
  R_up = r_crystal * np.stack([np.cos(angles_up), np.sin(angles_up)], axis=-1)

  angles_down = angles_up + np.pi / 4
  R_down = r_crystal * np.stack(
      [np.cos(angles_down), np.sin(angles_down)], axis=-1)

  return jnp.array(R_up), jnp.array(R_down)


def centered_square_log_psi(positions, n_up, R_up, R_down, alpha=1.0):
  """Compute log psi for a localized Gaussian Wigner crystal ansatz.

  psi = det(M_up) * det(M_down)
  where M_up[i,j] = exp(-alpha * |r_i - R_up_j|^2)
        M_down[i,j] = exp(-alpha * |r_i - R_down_j|^2)

  Args:
    positions: Flat array (N*2,). First n_up*2 entries are upper-layer,
               remaining are lower-layer.
    n_up: Number of upper-layer electrons.
    R_up: (n_up, 2) upper-layer lattice sites.
    R_down: (n_down, 2) lower-layer lattice sites.
    alpha: Gaussian width parameter (larger = more localized).

  Returns:
    Complex log psi (log|psi| + i*phase, where phase is 0 or pi).
  """
  pos_2d = jnp.reshape(positions, (-1, 2))
  n = pos_2d.shape[0]
  n_down = n - n_up

  r_up = pos_2d[:n_up]      # (n_up, 2)
  r_down = pos_2d[n_up:]    # (n_down, 2)

  # Gaussian overlap matrices: M[i,j] = exp(-alpha * |r_i - R_j|^2)
  diff_up = r_up[:, None, :] - R_up[None, :, :]    # (n_up, n_up, 2)
  M_up = jnp.exp(-alpha * jnp.sum(diff_up**2, axis=-1))  # (n_up, n_up)

  diff_down = r_down[:, None, :] - R_down[None, :, :]  # (n_down, n_down, 2)
  M_down = jnp.exp(-alpha * jnp.sum(diff_down**2, axis=-1))  # (n_down, n_down)

  # slogdet gives (sign, log|det|)
  sign_up, logabsdet_up = jnp.linalg.slogdet(M_up)
  sign_down, logabsdet_down = jnp.linalg.slogdet(M_down)

  log_abs = logabsdet_up + logabsdet_down
  total_sign = sign_up * sign_down
  phase = jnp.where(total_sign < 0, jnp.pi, 0.0)

  return log_abs + 1.j * phase


def sample_crystal_positions(key, n_up, n_down, R_up, R_down,
                             batch_size, sigma=0.5):
  """Sample electron positions from Gaussians centered on crystal sites.

  For pretraining, we want samples concentrated near the lattice sites
  where the target wavefunction has significant weight.

  Args:
    key: JAX random key.
    n_up, n_down: Number of up/down electrons.
    R_up: (n_up, 2) upper-layer sites.
    R_down: (n_down, 2) lower-layer sites.
    batch_size: Number of samples.
    sigma: Width of sampling Gaussians.

  Returns:
    positions: (batch_size, N*2) flat position arrays.
  """
  n_total = n_up + n_down
  R_all = jnp.concatenate([R_up, R_down], axis=0)  # (N, 2)

  noise = jax.random.normal(key, shape=(batch_size, n_total, 2)) * sigma
  pos = R_all[None, :, :] + noise  # (batch_size, N, 2)
  return jnp.reshape(pos, (batch_size, n_total * 2))
