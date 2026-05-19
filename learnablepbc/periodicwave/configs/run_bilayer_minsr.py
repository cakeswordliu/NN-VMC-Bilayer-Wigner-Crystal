"""
Bilayer Wigner Crystal: MinSR optimizer production run.

Resumes from the best production checkpoint (step 4000, E~2.9, Lz~-94)
and continues with the minSR optimizer instead of KFAC.

MinSR inverts T = O O† (N_samples × N_samples) instead of S = O† O
(N_params × N_params), avoiding the KFAC approximation entirely.
This should yield more stable optimization without the intermittent
catastrophic spikes seen in the KFAC run.

Physics: Pure symmetric gauge, BilayerDiskCoulomb, 3D Jastrow.
"""

import functools
import importlib
import os
import time

import jax
import jax.numpy as jnp
import kfac_jax
from absl import logging

from periodicwave import base_config, constants, curvature_tags_and_blocks
from periodicwave import envelopes, hamiltonian
from periodicwave import loss as qmc_loss_functions
from periodicwave import mcmc, networks, CustomPsiformer
from periodicwave import train as train_module
from periodicwave import checkpoint as ckpt_module
from periodicwave import minsr as minsr_module
from periodicwave.pbc import hamiltonian as pbc_hamiltonian
from periodicwave.utils import statistics

logging.set_verbosity(logging.INFO)

import kfac_jax._src.utils.parallel as _kfac_parallel
_kfac_parallel.using_legacy_pmap = lambda: True
print("JAX devices:", jax.devices())
jax.config.update("jax_default_matmul_precision", "float32")

# ======================== Physics ========================
N_ELEC       = 16
N_UP         = 8
N_DOWN       = 8
NU           = 1.0 / 5.0
ELL_B        = 1.0
B_FIELD      = 1.0
DISK_SEP     = 0.1
EPSILON      = 1.0
D_LAYER      = 2.38
SOFTENING    = 1e-5

# ======================== Resume ========================
RESTORE_FILE = os.path.join(os.getcwd(),
    'ckpts_bilayer_production', 'qmcjax_ckpt_004000.npz')

# ======================== Training ========================
VMC_STEPS        = 20000
BATCH_SIZE       = 2048
MCMC_STEPS       = 10
MCMC_WIDTH_INIT  = 0.2
BURN_IN          = 100

CKPT_DIR         = os.path.join(os.getcwd(), 'ckpts_bilayer_minsr')
CKPT_EVERY       = 1000

# MinSR hyperparameters
LR               = 0.001
LR_DELAY         = 3000.0
LR_DECAY         = 1.0
CLIP_LOCAL_E     = 3.0
MINSR_RCOND      = 1e-5
N_JAC_SAMPLES    = 128      # Subsample for Jacobian (memory: 128 × N_params × 8 bytes)

# ======================== Config ========================
cfg = base_config.default()
cfg.system.electrons   = (N_UP, N_DOWN)
cfg.system.ndim        = 2
cfg.system.pbc_lattice = None

cfg.system.make_local_energy_fn = "periodicwave.pbc.hamiltonian.local_energy"
cfg.system.make_local_energy_kwargs = {
    "lattice": None,
    "potential_type": "BilayerDiskCoulomb",
    "potential_kwargs": {
        "n_elec": N_ELEC, "d_layer": D_LAYER,
        "epsilon": EPSILON, "nu": NU, "ell_B": ELL_B,
        "disk_sep": DISK_SEP, "softening_eps": SOFTENING,
    },
    "kinetic_kwargs": {
        "laplacian_method": "folx",
        "magnetic_field": B_FIELD,
    },
}

cfg.batch_size = BATCH_SIZE

# ======================== Device bookkeeping ========================
num_devices      = jax.local_device_count()
num_hosts        = jax.device_count() // num_devices
host_batch_size  = BATCH_SIZE // num_hosts
device_batch_size = host_batch_size // num_devices
data_shape       = (num_devices, device_batch_size)
print(f"Devices: {num_devices} | host_batch: {host_batch_size} "
      f"| device_batch: {device_batch_size}")

nspins  = cfg.system.electrons
atoms   = jnp.stack([jnp.array([0.0, 0.0])])
charges = jnp.array([0.0])

batch_atoms   = kfac_jax.utils.replicate_all_local_devices(
    jnp.tile(atoms[None], [device_batch_size, 1, 1]))
batch_charges = kfac_jax.utils.replicate_all_local_devices(
    jnp.tile(charges[None], [device_batch_size, 1]))

# ======================== Build network ========================
feature_layer = networks.make_ferminet_features(
    natoms=1, nspins=nspins, ndim=2)
envelope = envelopes.make_isotropic_envelope()

network = CustomPsiformer.make_fermi_net(
    nspins, charges, ndim=2, determinants=4,
    envelope=envelope, feature_layer=feature_layer,
    jastrow="SIMPLE_EE",
    jastrow_kwargs={"ndim": 2, "interaction_strength": EPSILON, "d_layer": D_LAYER},
    complex_output=True, bias_orbitals=False, pbc_lattice=None,
    num_layers=3, num_heads=8, attn_dim=64, value_dim=64,
    mlp_dim=256, num_perceptrons_per_layer=2,
    use_layer_norm=False, mlp_activation_fct="GELU",
    spin_blind=False,
)

# ======================== Restore checkpoint ========================
print(f"\nRestoring from: {RESTORE_FILE}")
t_start, data, params, _opt_state, mcmc_width = ckpt_module.restore(
    RESTORE_FILE, batch_size=BATCH_SIZE)
print(f"Restored at iteration {t_start}")

signed_network = network.apply
logabs_network = lambda *a, **kw: signed_network(*a, **kw)[1]
batch_network  = jax.vmap(logabs_network,
                          in_axes=(None, 0, 0, 0, 0), out_axes=0)

def log_network(*a, **kw):
    phase, mag = signed_network(*a, **kw)
    return mag + 1.j * phase

# ======================== MCMC + L_z ========================
key = jax.random.PRNGKey(42 + t_start)
sharded_key = kfac_jax.utils.make_different_rng_key_on_all_devices(key)

mcmc_step = mcmc.make_mcmc_step(
    batch_network, device_batch_size,
    steps=MCMC_STEPS, ndim=2, blocks=1)

local_Lz_fn = pbc_hamiltonian.make_local_Lz(
    signed_network, complex_output=True)
batch_Lz = jax.vmap(
    local_Lz_fn,
    in_axes=(None,
             networks.FermiNetData(positions=0, spins=0,
                                   atoms=0, charges=0)))

@constants.pmap
def compute_Lz(params, data):
    return constants.pmean(jnp.mean(batch_Lz(params, data)))

# ======================== Burn-in ========================
print(f"\nBurn-in: {BURN_IN} MCMC steps (re-thermalizing walkers) ...")
burn_in_step = train_module.make_training_step(
    mcmc_step=mcmc_step, optimizer_step=train_module.null_update)
for t in range(BURN_IN):
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    data, params, *_ = burn_in_step(
        data, params, state=None, key=subkeys, mcmc_width=mcmc_width)
print("Burn-in complete.")

# ================================================================
#  VMC with MinSR
# ================================================================
print("\n" + "=" * 60)
print(f" Bilayer Disk — MinSR optimizer")
print(f" Resumed from ckpt {t_start}")
print(f" lr={LR}, delay={LR_DELAY}, clip={CLIP_LOCAL_E}, rcond={MINSR_RCOND}")
print(f" Steps: {VMC_STEPS}")
print("=" * 60)

# Local energy
le_mod_name, le_fn_name = cfg.system.make_local_energy_fn.rsplit(".", 1)
le_mod = importlib.import_module(le_mod_name)
make_le = getattr(le_mod, le_fn_name)
local_energy_fn = make_le(
    f=signed_network, charges=charges, nspins=nspins,
    complex_output=True, use_scan=False,
    **cfg.system.make_local_energy_kwargs)

# Learning rate schedule
def lr_schedule(t_):
    return LR * jnp.power(1.0 / (1.0 + t_ / LR_DELAY), LR_DECAY)

# Build minSR training step
vmc_step = minsr_module.make_minsr_training_step(
    mcmc_step=mcmc_step,
    log_network=log_network,
    signed_network=signed_network,
    local_energy_fn=local_energy_fn,
    lr_schedule=lr_schedule,
    clip_local_energy=CLIP_LOCAL_E,
    clip_from_median=True,
    complex_output=True,
    rcond=MINSR_RCOND,
    reset_if_nan=True,
    n_jac_samples=N_JAC_SAMPLES,
)

# MinSR state: just a step counter
minsr_state = {'t': kfac_jax.utils.replicate_all_local_devices(jnp.zeros([], dtype=jnp.int32))}

# ======================== Training loop ========================
ckpt_save_path = ckpt_module.create_save_path(CKPT_DIR)
weighted_stats = None
t0 = time.time()
for t in range(VMC_STEPS):
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    data, params, minsr_state, loss, aux_data, pmove = vmc_step(
        data, params, minsr_state, subkeys, mcmc_width)

    loss_val  = float(loss[0].real)
    pmove_val = float(pmove[0])
    loc_std   = float(jnp.sqrt(aux_data.variance[0].real))

    weighted_stats = statistics.exponentialy_weighted_stats(
        alpha=0.1, observation=loss_val, previous_stats=weighted_stats)

    if t % 100 == 0 and t > 0:
        if pmove_val > 0.55:
            mcmc_width = mcmc_width * 1.1
        elif pmove_val < 0.50:
            mcmc_width = mcmc_width * 0.9

    global_t = t_start + t
    if t % 10 == 0 or t == VMC_STEPS - 1:
        msg = (f"  vmc {global_t:5d} | E {loss_val:+.6f} "
               f"| ewvar {weighted_stats.variance:.6f} "
               f"| std_loc {loc_std:.4f} | pmove {pmove_val:.2f}")
        if t % 100 == 0 or t == VMC_STEPS - 1:
            Lz = compute_Lz(params, data)
            msg += f" | Lz {float(Lz[0].real):.2f}"
        print(msg)

    if (t + 1) % CKPT_EVERY == 0 or t == VMC_STEPS - 1:
        ckpt_module.save(ckpt_save_path, global_t + 1, data, params,
                         None, mcmc_width)

vmc_time = time.time() - t0
Lz = compute_Lz(params, data)
print(f"\n{'=' * 60}")
print(f" Final  E     = {float(loss[0].real):.6f}")
print(f" VMC time: {vmc_time:.0f}s")
print(f" Final  Lz    = {float(Lz[0].real):.2f}")
print(f" Global iters = {t_start} -> {t_start + VMC_STEPS}")
print(f"{'=' * 60}")
