"""
Constrained VMC: SIMPLE_EE + Laughlin phase penalty.

Proves the code can maintain a symmetric FQH droplet (not Wigner molecule)
by adding a soft constraint forcing the wavefunction phase to match Laughlin.

Strategy:
  Stage 1: Brief pretraining (500 steps) to seed Laughlin phase structure.
  Stage 2: Constrained VMC with AdamW:
           L_total = L_VMC + penalty_weight * mean(1 - cos(phase_model - phase_Laughlin))
"""

import functools
import importlib
import os
import time

import jax
import jax.numpy as jnp
import kfac_jax
import optax
from absl import logging

from periodicwave import base_config, constants, curvature_tags_and_blocks
from periodicwave import envelopes
from periodicwave import loss as qmc_loss_functions
from periodicwave import mcmc, networks, CustomPsiformer
from periodicwave import train as train_module
from periodicwave import checkpoint as ckpt_module
from periodicwave.pbc import hamiltonian as pbc_hamiltonian
from periodicwave.utils import statistics

logging.set_verbosity(logging.INFO)
print("JAX devices:", jax.devices())
jax.config.update("jax_default_matmul_precision", "float32")

# ======================== Physics ========================
N_ELEC       = 6
NU           = 1.0 / 3.0
M_LAUGHLIN   = 3
ELL_B        = 1.0
B_FIELD      = 1.0
DISK_SEP     = 0.1
EPSILON      = 1.0
TARGET_LZ    = M_LAUGHLIN * N_ELEC * (N_ELEC - 1) // 2

# ======================== Training hyper-params ========================
PRETRAIN_STEPS   = 500
PRETRAIN_LR      = 0.001
VMC_STEPS        = 2000
VMC_LR           = 0.001
PENALTY_WEIGHT   = 10.0
BATCH_SIZE       = 4096
MCMC_STEPS       = 10
MCMC_WIDTH_INIT  = 0.2
BURN_IN          = 200
CLIP_E           = 5.0

CKPT_DIR = os.path.join(os.getcwd(), 'ckpts_fqh_constrained')

# ======================== Laughlin target ========================
def laughlin_log_psi(positions):
    x = jnp.reshape(positions, (-1, 2))
    z = x[:, 0] + 1.j * x[:, 1]
    n = z.shape[0]
    i_idx, j_idx = jnp.triu_indices(n, k=1)
    dz = z[i_idx] - z[j_idx]
    log_dz = jnp.log(jnp.abs(dz) + 1e-12) + 1.j * jnp.angle(dz)
    jastrow = M_LAUGHLIN * jnp.sum(log_dz)
    gauss = -jnp.sum(jnp.abs(z) ** 2) / (4.0 * ELL_B ** 2)
    return jastrow + gauss

# ======================== Config ========================
cfg = base_config.default()
cfg.system.electrons   = (N_ELEC, 0)
cfg.system.ndim        = 2
cfg.system.pbc_lattice = None
cfg.system.make_local_energy_fn = "periodicwave.pbc.hamiltonian.local_energy"
cfg.system.make_local_energy_kwargs = {
    "lattice": None,
    "potential_type": "DiskCoulomb",
    "potential_kwargs": {
        "n_elec": N_ELEC, "epsilon": EPSILON,
        "nu": NU, "ell_B": ELL_B, "disk_sep": DISK_SEP,
    },
    "kinetic_kwargs": {
        "laplacian_method": "folx",
        "magnetic_field": B_FIELD,
    },
}

# ======================== Device bookkeeping ========================
num_devices       = jax.local_device_count()
num_hosts         = jax.device_count() // num_devices
host_batch_size   = BATCH_SIZE // num_hosts
device_batch_size = host_batch_size // num_devices
data_shape        = (num_devices, device_batch_size)
nspins  = cfg.system.electrons
atoms   = jnp.stack([jnp.array([0.0, 0.0])])
charges = jnp.array([0.0])
batch_atoms   = kfac_jax.utils.replicate_all_local_devices(
    jnp.tile(atoms[None], [device_batch_size, 1, 1]))
batch_charges = kfac_jax.utils.replicate_all_local_devices(
    jnp.tile(charges[None], [device_batch_size, 1]))

# ======================== Build network (SIMPLE_EE) ========================
feature_layer = networks.make_ferminet_features(natoms=1, nspins=nspins, ndim=2)
envelope = envelopes.make_isotropic_envelope()

network = CustomPsiformer.make_fermi_net(
    nspins, charges, ndim=2, determinants=4,
    envelope=envelope, feature_layer=feature_layer,
    jastrow="SIMPLE_EE",
    jastrow_kwargs={"ndim": 2, "interaction_strength": EPSILON},
    complex_output=True, bias_orbitals=False, pbc_lattice=None,
    num_layers=2, num_heads=8, attn_dim=64, value_dim=64,
    mlp_dim=256, num_perceptrons_per_layer=2,
    use_layer_norm=False, mlp_activation_fct="GELU",
)

key = jax.random.PRNGKey(42)
key, subkey = jax.random.split(key)
params = network.init(subkey)
params = kfac_jax.utils.replicate_all_local_devices(params)

signed_network = network.apply
logabs_network = lambda *a, **kw: signed_network(*a, **kw)[1]
batch_network  = jax.vmap(logabs_network, in_axes=(None, 0, 0, 0, 0), out_axes=0)

def log_network(*a, **kw):
    phase, mag = signed_network(*a, **kw)
    return mag + 1.j * phase

batch_log_network = jax.vmap(log_network, in_axes=(None, 0, 0, 0, 0), out_axes=0)

# ======================== Walkers ========================
key, subkey = jax.random.split(key)
subkey = jax.random.fold_in(subkey, jax.process_index())
pos, spins = train_module.init_electrons_gaussian(
    subkey, nspins=nspins, ndim=2,
    batch_size=host_batch_size, init_width=2.0)
pos   = kfac_jax.utils.broadcast_all_local_devices(
    jnp.reshape(pos, data_shape + (-1,)))
spins = kfac_jax.utils.broadcast_all_local_devices(
    jnp.reshape(spins, data_shape + (-1,)))
data = networks.FermiNetData(
    positions=pos, spins=spins, atoms=batch_atoms, charges=batch_charges)
mcmc_width = kfac_jax.utils.replicate_all_local_devices(jnp.asarray(MCMC_WIDTH_INIT))
sharded_key = kfac_jax.utils.make_different_rng_key_on_all_devices(key)

# ======================== MCMC + L_z ========================
mcmc_step = mcmc.make_mcmc_step(
    batch_network, device_batch_size, steps=MCMC_STEPS, ndim=2, blocks=1)
pmapped_mcmc = constants.pmap(mcmc_step, donate_argnums=1)

# Laughlin MCMC for pretraining
def laughlin_batch_logabs(params, pos, spins, atoms, charges):
    return jax.vmap(lambda p: laughlin_log_psi(p).real)(pos)
pretrain_mcmc_step = mcmc.make_mcmc_step(
    laughlin_batch_logabs, device_batch_size, steps=MCMC_STEPS, ndim=2, blocks=1)
pmapped_pretrain_mcmc = constants.pmap(pretrain_mcmc_step, donate_argnums=1)

local_Lz_fn = pbc_hamiltonian.make_local_Lz(signed_network, complex_output=True)
batch_Lz = jax.vmap(local_Lz_fn,
    in_axes=(None, networks.FermiNetData(positions=0, spins=0, atoms=0, charges=0)))

@constants.pmap
def compute_Lz(params, data):
    return constants.pmean(jnp.mean(batch_Lz(params, data)))

# ======================== Burn-in (Laughlin MCMC) ========================
print(f"\nBurn-in: {BURN_IN} MCMC steps (Laughlin target) ...")
burn_in_step = train_module.make_training_step(
    mcmc_step=pretrain_mcmc_step, optimizer_step=train_module.null_update)
for t in range(BURN_IN):
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    data, params, *_ = burn_in_step(
        data, params, state=None, key=subkeys, mcmc_width=mcmc_width)
print("Burn-in complete.")

# ================================================================
#  STAGE 1: Brief Pretraining (seed Laughlin phase)
# ================================================================
print("\n" + "=" * 60)
print(f" STAGE 1: PRETRAIN ({PRETRAIN_STEPS} steps)")
print("=" * 60)

pretrain_loss_fn = qmc_loss_functions.make_pretrain_loss_phase_invariant(
    log_network, laughlin_log_psi, phase_weight=5.0)
pretrain_opt = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(PRETRAIN_LR))
pretrain_opt_state = jax.pmap(pretrain_opt.init)(params)

@functools.partial(constants.pmap, donate_argnums=(0, 2))
def pretrain_step(params, data, opt_state):
    loss, grads = jax.value_and_grad(pretrain_loss_fn)(params, data)
    grads = constants.pmean(grads)
    updates, new_state = pretrain_opt.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)
    return new_params, new_state, loss

for t in range(PRETRAIN_STEPS):
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    data, pmove = pmapped_pretrain_mcmc(params, data, subkeys, mcmc_width)
    params, pretrain_opt_state, loss = pretrain_step(params, data, pretrain_opt_state)
    if t % 100 == 0 or t == PRETRAIN_STEPS - 1:
        Lz = compute_Lz(params, data)
        print(f"  pretrain {t:4d} | loss {float(loss[0]):.4f} "
              f"| Lz {float(Lz[0].real):.2f}")

# ================================================================
#  Re-burn-in with network MCMC
# ================================================================
print(f"\nRe-burn-in: {BURN_IN} MCMC steps (network) ...")
mcmc_width = kfac_jax.utils.replicate_all_local_devices(jnp.asarray(MCMC_WIDTH_INIT))
net_burn_in = train_module.make_training_step(
    mcmc_step=mcmc_step, optimizer_step=train_module.null_update)
for t in range(BURN_IN):
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    data, params, *_ = net_burn_in(
        data, params, state=None, key=subkeys, mcmc_width=mcmc_width)
print("Re-burn-in complete.")

# ================================================================
#  STAGE 2: Constrained VMC (AdamW + phase penalty)
# ================================================================
print("\n" + "=" * 60)
print(f" STAGE 2: Constrained VMC ({VMC_STEPS} steps)")
print(f" lr={VMC_LR}, penalty_weight={PENALTY_WEIGHT}")
print("=" * 60)

# Local energy
le_mod_name, le_fn_name = cfg.system.make_local_energy_fn.rsplit(".", 1)
le_mod = importlib.import_module(le_mod_name)
make_le = getattr(le_mod, le_fn_name)
local_energy_fn = make_le(
    f=signed_network, charges=charges, nspins=nspins,
    complex_output=True, use_scan=False,
    **cfg.system.make_local_energy_kwargs)
batch_local_energy = jax.vmap(
    local_energy_fn, in_axes=(None, None, networks.FermiNetData(
        positions=0, spins=0, atoms=0, charges=0)))

# Constrained VMC loss for AdamW
def constrained_vmc_loss(params, key, data):
    # --- VMC energy estimator ---
    log_psi = batch_log_network(
        params, data.positions, data.spins, data.atoms, data.charges)
    local_e = batch_local_energy(params, key, data)
    local_e = jax.lax.stop_gradient(local_e)

    mean_e = jnp.mean(local_e.real)
    diff_e = local_e.real - mean_e
    std_e = jnp.std(diff_e) + 1e-8
    clipped = jnp.clip(diff_e, -CLIP_E * std_e, CLIP_E * std_e)

    log_psi_centered = log_psi - jnp.mean(log_psi)
    vmc_loss = 2.0 * jnp.mean(clipped * log_psi_centered.conj()).real

    # --- Phase penalty (cosine distance to Laughlin) ---
    target_log = jax.vmap(laughlin_log_psi)(data.positions)
    phase_diff = log_psi.imag - target_log.imag
    penalty = jnp.mean(1.0 - jnp.cos(phase_diff))

    total = vmc_loss + PENALTY_WEIGHT * penalty
    return total, (mean_e, jnp.std(local_e.real), penalty)

vmc_opt = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adamw(VMC_LR, weight_decay=1e-5),
)
vmc_opt_state = jax.pmap(vmc_opt.init)(params)

@functools.partial(constants.pmap, donate_argnums=(0, 4))
def constrained_vmc_step(params, data, key, mcmc_width, opt_state):
    # MCMC
    data, pmove = mcmc_step(params, data, key, mcmc_width)
    # Gradient
    (loss, aux), grads = jax.value_and_grad(
        constrained_vmc_loss, has_aux=True)(params, key, data)
    grads = constants.pmean(grads)
    updates, new_opt_state = vmc_opt.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)
    return new_params, data, new_opt_state, loss, aux, pmove

# ======================== Training loop ========================
ckpt_save_path = ckpt_module.create_save_path(CKPT_DIR)
t0 = time.time()
for t in range(VMC_STEPS):
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    params, data, vmc_opt_state, loss_val, aux, pmove = constrained_vmc_step(
        params, data, subkeys, mcmc_width, vmc_opt_state)

    mean_e   = float(aux[0][0])
    std_e    = float(aux[1][0])
    penalty  = float(aux[2][0])
    pmove_v  = float(pmove[0])

    if t % 100 == 0 and t > 0:
        if pmove_v > 0.55:
            mcmc_width = mcmc_width * 1.1
        elif pmove_v < 0.50:
            mcmc_width = mcmc_width * 0.9

    if t % 10 == 0 or t == VMC_STEPS - 1:
        msg = (f"  vmc {t:5d} | E {mean_e:+.4f} | std {std_e:.4f} "
               f"| penalty {penalty:.4f} | pmove {pmove_v:.2f}")
        if t % 100 == 0 or t == VMC_STEPS - 1:
            Lz = compute_Lz(params, data)
            msg += f" | Lz {float(Lz[0].real):.2f}"
        print(msg)

    if (t + 1) % 500 == 0 or t == VMC_STEPS - 1:
        ckpt_module.save(ckpt_save_path, t + 1, data, params, None, mcmc_width)

vmc_time = time.time() - t0
Lz = compute_Lz(params, data)
print(f"\n{'=' * 60}")
print(f" Final  E     = {mean_e:.6f}")
print(f" Final  Lz    = {float(Lz[0].real):.2f}  (target {TARGET_LZ})")
print(f" Final  penalty = {penalty:.6f}")
print(f" Time: {vmc_time:.0f}s")
print(f"{'=' * 60}")
