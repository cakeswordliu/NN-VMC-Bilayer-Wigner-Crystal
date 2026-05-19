"""Holomorphic neural network for FQH states.

Ansatz: Ψ = exp(NN(z)) × ∏_{i<j}(z_i - z_j)^m

NN is a holomorphic, permutation-invariant function of z_i = x_i + iy_i.
"""

import jax
import jax.numpy as jnp


def make_holomorphic_fqh_net(n_elec, laughlin_m=3,
                              n_features=6, hidden_dims=(32, 32)):
    ndim = 2
    n_layers = len(hidden_dims) + 1

    def init(key):
        params = {}
        dim_in = n_features
        for i, dim_out in enumerate(list(hidden_dims) + [1]):
            key, k1, k2 = jax.random.split(key, 3)
            scale = 0.01 / (dim_in ** 0.5)
            params[f'W{i}_re'] = jax.random.normal(k1, (dim_out, dim_in)) * scale
            params[f'W{i}_im'] = jax.random.normal(k2, (dim_out, dim_in)) * scale
            params[f'b{i}_re'] = jnp.zeros(dim_out)
            params[f'b{i}_im'] = jnp.zeros(dim_out)
            dim_in = dim_out
        return params

    def apply(params, pos, spins, atoms, charges):
        coords = pos.reshape(n_elec, ndim)
        z = coords[:, 0] + 1j * coords[:, 1]

        # Laughlin factor: m * Σ_{i<j} log(z_i - z_j)
        dz = z[:, None] - z[None, :]
        idx_i, idx_j = jnp.triu_indices(n_elec, k=1)
        log_laughlin = laughlin_m * jnp.sum(jnp.log(dz[idx_i, idx_j]))

        # Holomorphic NN on power-sum features
        features = jnp.stack([jnp.sum(z**k) / n_elec
                              for k in range(1, n_features + 1)])
        h = features
        for i in range(n_layers):
            W = params[f'W{i}_re'] + 1j * params[f'W{i}_im']
            b = params[f'b{i}_re'] + 1j * params[f'b{i}_im']
            h = W @ h + b
            if i < n_layers - 1:
                h = h + 0.1 * h * h

        log_psi = h[0] + log_laughlin
        return jnp.imag(log_psi), jnp.real(log_psi)

    return init, apply
