"""MinSR (Minimum Stochastic Reconfiguration) optimizer for neural QMC.

MinSR inverts the NTK matrix T = O O† (N_samples × N_samples) instead of the
S-matrix S = O† O (N_params × N_params) used by standard SR/KFAC.
This makes it tractable for deep networks where N_params >> N_samples.

To keep memory bounded, we subsample N_jac << N_batch walkers for Jacobian
computation. Local energies are still evaluated on the full batch.

Reference: Chen & Heyl, arXiv:2302.01941
"""

import functools
from typing import Optional

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.linalg import eigh

from periodicwave import constants
from periodicwave import networks
from periodicwave import loss as qmc_loss_functions


def _pinv_eig_solve(T: jnp.ndarray, b: jnp.ndarray,
                    rcond: float = 1e-5) -> jnp.ndarray:
    """Solve T x = b via eigendecomposition with smooth pseudo-inverse."""
    eig_vals, U = eigh(T)
    eig_abs = jnp.abs(eig_vals)
    max_eig = jnp.max(eig_abs)
    inv_factor = 1.0 + (rcond * max_eig / (eig_abs + 1e-30)) ** 6
    eig_inv = 1.0 / (eig_vals * inv_factor)
    eig_inv = jnp.where(eig_abs > 0.0, eig_inv, 0.0)
    return U @ (eig_inv * (U.conj().T @ b))


def make_minsr_training_step(
    mcmc_step,
    log_network,
    signed_network,
    local_energy_fn,
    lr_schedule,
    clip_local_energy: float = 3.0,
    clip_from_median: bool = True,
    complex_output: bool = True,
    rcond: float = 1e-5,
    reset_if_nan: bool = True,
    n_jac_samples: int = 128,
):
    """Factory to create a training step using minSR optimizer.

    Args:
        mcmc_step: MCMC step function (not yet pmapped).
        log_network: log(psi) network function.
        signed_network: (phase, log|psi|) network function.
        local_energy_fn: local energy function.
        lr_schedule: callable(t) -> learning rate.
        clip_local_energy: clipping scale for local energy.
        clip_from_median: clip from median if True.
        complex_output: complex wavefunction flag.
        rcond: pseudo-inverse eigenvalue cutoff.
        reset_if_nan: reset to previous params on NaN.
        n_jac_samples: number of samples to use for Jacobian computation.
            Must be << N_batch to keep memory bounded. The full batch is
            still used for energy evaluation and MCMC. Typical: 64-256.

    Returns:
        step: callable(data, params, state, key, mcmc_width) -> StepResults
    """
    batch_local_energy = jax.vmap(
        local_energy_fn,
        in_axes=(None, 0,
                 networks.FermiNetData(positions=0, spins=0, atoms=0, charges=0)),
        out_axes=(0, 0),
    )

    logabs_network = lambda *a, **kw: signed_network(*a, **kw)[1]
    batch_logabs = jax.vmap(logabs_network,
                            in_axes=(None, 0, 0, 0, 0), out_axes=0)

    def _single_jac(params, pos, spins, atoms, charges):
        """Compute d(log psi) / d(theta) for a single sample via vjp."""
        def f(p):
            return log_network(p, pos, spins, atoms, charges)

        primals, vjp_fn = jax.vjp(f, params)

        if complex_output:
            # Need gradient of both real and imaginary parts
            jac_real_tree = vjp_fn(1.0 + 0.0j)[0]
            jac_imag_tree = vjp_fn(0.0 + 1.0j)[0]
            real_leaves = jax.tree_util.tree_leaves(jac_real_tree)
            imag_leaves = jax.tree_util.tree_leaves(jac_imag_tree)
            real_flat = jnp.concatenate([l.ravel() for l in real_leaves])
            imag_flat = jnp.concatenate([l.ravel() for l in imag_leaves])
            return real_flat + 1j * imag_flat
        else:
            jac_tree = vjp_fn(1.0)[0]
            leaves = jax.tree_util.tree_leaves(jac_tree)
            return jnp.concatenate([l.ravel() for l in leaves])

    # Checkpointed version to save memory during vmap
    _single_jac_ckpt = jax.checkpoint(_single_jac)

    def _compute_jacobian(params, data):
        """Compute Jacobian for a batch of samples, using checkpoint to save memory."""
        return jax.vmap(
            lambda pos, sp, at, ch: _single_jac_ckpt(params, pos, sp, at, ch)
        )(data.positions, data.spins, data.atoms, data.charges)

    def _flatten_params(params):
        leaves = jax.tree_util.tree_leaves(params)
        return jnp.concatenate([l.ravel() for l in leaves])

    def _unflatten_params(flat, params_template):
        leaves = jax.tree_util.tree_leaves(params_template)
        shapes = [l.shape for l in leaves]
        sizes = [l.size for l in leaves]
        splits = np.cumsum(sizes[:-1]).tolist()
        flat_leaves = jnp.split(flat, splits)
        new_leaves = [fl.reshape(s) for fl, s in zip(flat_leaves, shapes)]
        return jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(params_template), new_leaves)

    @constants.pmap
    def _minsr_step(params, data, key, t):
        """Single-device minSR step (pmapped)."""
        loss_key, jac_key = jax.random.split(key)
        N_batch = data.positions.shape[0]

        # --- 1. Evaluate local energy on FULL batch ---
        keys = jax.random.split(loss_key, num=N_batch)
        e_l, e_l_mat = batch_local_energy(params, keys, data)

        e_mean = constants.pmean(jnp.mean(e_l))
        loss_diff = e_l - e_mean
        variance = constants.pmean(jnp.mean(loss_diff * jnp.conj(loss_diff)))

        aux_data = qmc_loss_functions.AuxiliaryLossData(
            energy=e_mean,
            variance=variance.real,
            local_energy=e_l,
            clipped_energy=e_l,
        )

        # --- 2. Subsample for Jacobian computation ---
        # Pick n_jac_samples random indices from the batch
        N_jac = jnp.minimum(n_jac_samples, N_batch)
        jac_idx = jax.random.choice(jac_key, N_batch, shape=(n_jac_samples,),
                                    replace=False)
        jac_data = networks.FermiNetData(
            positions=data.positions[jac_idx],
            spins=data.spins[jac_idx],
            atoms=data.atoms[jac_idx],
            charges=data.charges[jac_idx],
        )
        e_l_jac = e_l[jac_idx]

        # Clip local energies (on subsampled set)
        e_mean_jac = constants.pmean(jnp.mean(e_l_jac))
        if clip_local_energy > 0.0:
            _, e_diff = qmc_loss_functions.clip_local_values(
                e_l_jac, e_mean_jac, clip_local_energy,
                clip_from_median, True, complex_output)
        else:
            e_diff = e_l_jac - e_mean_jac

        # --- 3. Compute Jacobian on subsample ---
        jac = _compute_jacobian(params, jac_data)  # (N_jac, N_params)

        # --- 4. Center Jacobian ---
        O_mean = constants.pmean(jnp.mean(jac, axis=0))
        Obar = jac - O_mean[None, :]
        N_s = n_jac_samples

        # --- 5. Build T matrix and solve ---
        if complex_output:
            # Stack real/imag for real-valued linear algebra
            Obar_stacked = jnp.concatenate([Obar.real, Obar.imag], axis=0)
            Ebar = jnp.concatenate([e_diff.real, e_diff.imag]) / jnp.sqrt(N_s)
            Obar_scaled = Obar_stacked / jnp.sqrt(N_s)
        else:
            Ebar = e_diff / jnp.sqrt(N_s)
            Obar_scaled = Obar / jnp.sqrt(N_s)

        # T is (N_eff × N_eff) where N_eff = 2*N_jac for complex
        T = Obar_scaled @ Obar_scaled.T

        # Solve T x = Ebar
        x = _pinv_eig_solve(T, Ebar, rcond=rcond)

        # Project back: delta_theta = Obar_scaled† x
        delta_theta = Obar_scaled.T @ x

        # --- 6. Apply learning rate and update ---
        lr = lr_schedule(t)
        delta_theta = lr * delta_theta

        flat_params = _flatten_params(params)
        new_flat = flat_params - delta_theta
        new_params = _unflatten_params(new_flat, params)

        return new_params, e_mean, aux_data

    pmapped_mcmc = constants.pmap(mcmc_step, donate_argnums=1)

    def step(data, params, state, key, mcmc_width):
        """Full training step: MCMC + minSR update."""
        import kfac_jax

        # MCMC
        mcmc_keys, loss_keys = kfac_jax.utils.p_split(key)
        data, pmove = pmapped_mcmc(params, data, mcmc_keys, mcmc_width)

        if reset_if_nan:
            old_params = jax.tree_util.tree_map(
                lambda x: (1.0 * x).astype(x.dtype), params)

        # MinSR step
        new_params, loss, aux_data = _minsr_step(
            params, data, loss_keys, state['t'])

        if reset_if_nan:
            has_nan = bool(jnp.any(jnp.isnan(loss)))
            if has_nan:
                new_params = old_params

        # Increment step counter
        new_state = {'t': state['t'] + 1}

        return data, new_params, new_state, loss, aux_data, pmove

    return step
