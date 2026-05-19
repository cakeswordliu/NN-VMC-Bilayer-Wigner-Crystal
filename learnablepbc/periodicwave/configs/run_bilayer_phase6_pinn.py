"""
Bilayer Wigner Crystal — Phase VI: Physics-Informed Residual Ansatz (PINN)
Targeting: Phase III (Centered Square), Narasimhan & Ho, PRB 52, 12291 (1995)

Architecture: Analytic LLL Coherent State Backbone + Psiformer Residual
  total log psi = log_psi_base(pos) + NN(pos)
  where log_psi_base = log det[phi(r_i^up, R_j^up)] + log det[phi(r_k^dn, R_l^dn)]
  and phi(r, R) is the exact LLL coherent state centered at site R.

Key advantages over unconstrained NN:
  1. Coherent state naturally cancels |A|^2 divergence in kinetic energy.
  2. NN initialized to zero → starts exactly at the crystal state.
  3. MCMC walkers initialized at lattice sites → instant equilibration.
  4. No L_z penalty needed (crystal spontaneously breaks rotational symmetry).

Geometry: PBC (Ewald Coulomb), symmetric gauge kinetic energy.
Optimizer: minSR, no pretraining.
"""

import importlib
import math
import os
import time

import jax
import jax.numpy as jnp
import kfac_jax
from absl import logging

from periodicwave import base_config, constants
from periodicwave import envelopes
from periodicwave import loss as qmc_loss_functions
from periodicwave import mcmc, networks, CustomPsiformer
from periodicwave import train as train_module
from periodicwave import checkpoint as ckpt_module
from periodicwave import minsr as minsr_module
from periodicwave.pbc import hamiltonian as pbc_hamiltonian
from periodicwave.utils import statistics
from periodicwave.bilayer_coherent_state import (
    make_log_psi_base,
    make_centered_square_lattice,
    L_BOX, N_ELEC, N_UP, N_DOWN, D_LAYER, ELL_B, NU, a_WS,
    R_UP_PHASE3, R_DOWN_PHASE3,
)

logging.set_verbosity(logging.INFO)

import kfac_jax._src.utils.parallel as _kfac_parallel
_kfac_parallel.using_legacy_pmap = lambda: True
print("JAX devices:", jax.devices())
jax.config.update("jax_default_matmul_precision", "float32")

# ======================== Physics ========================
EPSILON      = 1.0
B_FIELD      = 1.0
GAUGE_RC     = 15.0    # Screened gauge cutoff (well outside crystal, ~7 ell_B)

print(f"L_BOX  = {L_BOX:.4f}")
print(f"a_WS   = {a_WS:.4f}, D/a = {D_LAYER/a_WS:.4f}")
print(f"R_up   = {R_UP_PHASE3}")
print(f"R_down = {R_DOWN_PHASE3}")

# PBC lattice: square box
pbc_lattice = jnp.eye(2) * L_BOX

# ======================== Training ========================
VMC_STEPS        = 50000
BATCH_SIZE       = 4000
MCMC_STEPS       = 10
BURN_IN          = 100
WALKER_SIGMA     = 0.1    # Tight Gaussians around lattice sites

CKPT_DIR  = os.path.join(os.getcwd(), 'ckpts_bilayer_phase6_pinn')
CKPT_EVERY = 1000

# minSR hyperparameters
LR            = 3e-3
LR_DELAY      = 20000.0
LR_DECAY      = 1.0
CLIP_LOCAL_E  = 2.0
MINSR_RCOND   = 1e-4
N_JAC_SAMPLES = 64

# ======================== Config ========================
cfg = base_config.default()
cfg.system.electrons   = (N_UP, N_DOWN)
cfg.system.ndim        = 2
cfg.system.pbc_lattice = pbc_lattice

cfg.system.make_local_energy_fn = "periodicwave.pbc.hamiltonian.local_energy"
cfg.system.make_local_energy_kwargs = {
    "lattice": pbc_lattice,
    "potential_type": "BilayerCoulomb",
    "potential_kwargs": {
        "d_layer": D_LAYER,
        "interaction_energy_scale": EPSILON,
    },
    "kinetic_kwargs": {
        "laplacian_method": "folx",
        "magnetic_field": B_FIELD,
        "gauge_screening_Rc": GAUGE_RC,
    },
}

cfg.batch_size = BATCH_SIZE

# ======================== Device bookkeeping ========================
num_devices       = jax.local_device_count()
num_hosts         = jax.device_count() // num_devices
host_batch_size   = BATCH_SIZE // num_hosts
device_batch_size = host_batch_size // num_devices
data_shape        = (num_devices, device_batch_size)
print(f"Devices: {num_devices} | host_batch: {host_batch_size} "
      f"| device_batch: {device_batch_size}")

nspins  = cfg.system.electrons
atoms   = jnp.stack([jnp.array([0.0, 0.0])])
charges = jnp.array([0.0])

batch_atoms   = kfac_jax.utils.replicate_all_local_devices(
    jnp.tile(atoms[None],   [device_batch_size, 1, 1]))
batch_charges = kfac_jax.utils.replicate_all_local_devices(
    jnp.tile(charges[None], [device_batch_size, 1]))

# ======================== Coherent state backbone ========================
log_psi_base_fn = make_log_psi_base(R_UP_PHASE3, R_DOWN_PHASE3, ELL_B)

# ======================== Build network ========================
feature_layer = networks.make_ferminet_features(natoms=1, nspins=nspins, ndim=2)
envelope      = envelopes.make_isotropic_envelope()

network = CustomPsiformer.make_fermi_net(
    nspins, charges, ndim=2, determinants=4,
    envelope=envelope, feature_layer=feature_layer,
    jastrow="SIMPLE_EE",
    jastrow_kwargs={
        "ndim": 2,
        "interaction_strength": EPSILON,
        "d_layer": D_LAYER,
        "mic_box_L": L_BOX,
    },
    complex_output=True, bias_orbitals=False,
    # Pass pbc_lattice=None to the network: the periodic feature layer uses
    # a different r_ae shape that breaks axis-2 concatenation in the standard
    # feature layer.  The Jastrow uses mic_box_L for its own MIC; the
    # Hamiltonian uses the full Ewald lattice independently.
    pbc_lattice=None,
    num_layers=2, num_heads=4, attn_dim=32, value_dim=32,
    mlp_dim=128, num_perceptrons_per_layer=2,
    use_layer_norm=False, mlp_activation_fct="GELU",
    spin_blind=False,
    # Physics-informed residual:
    log_psi_base=log_psi_base_fn,
    zero_init_output=False,
)

key = jax.random.PRNGKey(42)
key, init_key = jax.random.split(key)
params = network.init(init_key)
params = kfac_jax.utils.replicate_all_local_devices(params)

signed_network = network.apply
logabs_network = lambda *a, **kw: signed_network(*a, **kw)[1]
batch_network  = jax.vmap(logabs_network, in_axes=(None, 0, 0, 0, 0), out_axes=0)

def log_network(*a, **kw):
    phase, mag = signed_network(*a, **kw)
    return mag + 1.j * phase

# ======================== Walker initialization at lattice sites ========================
# Place walkers as tight Gaussians (sigma=WALKER_SIGMA) around each lattice site.
# R_up  -> first N_UP electron slots
# R_down -> last N_DOWN electron slots
# This ensures MCMC starts in the crystal basin — instant equilibration.
key, pos_key = jax.random.split(key)

R_up_np   = jnp.array(R_UP_PHASE3)    # (4, 2)
R_down_np = jnp.array(R_DOWN_PHASE3)  # (4, 2)
R_all = jnp.concatenate([R_up_np, R_down_np], axis=0)  # (8, 2)
centers = R_all.reshape(-1)  # (16,) = N_ELEC * 2

# Batch: add small Gaussian noise around centers
noise = jax.random.normal(pos_key, (BATCH_SIZE, N_ELEC * 2)) * WALKER_SIGMA
init_positions = centers[None, :] + noise  # (BATCH_SIZE, 16)

spin_up   = jnp.ones(N_UP)
spin_down = -jnp.ones(N_DOWN)
spins_1d  = jnp.concatenate([spin_up, spin_down])
init_spins = jnp.tile(spins_1d[None], [BATCH_SIZE, 1])

data = networks.FermiNetData(
    positions=init_positions.reshape(data_shape + (N_ELEC * 2,)),
    spins=init_spins.reshape(data_shape + (N_ELEC,)),
    atoms=batch_atoms,
    charges=batch_charges,
)

mcmc_width = kfac_jax.utils.replicate_all_local_devices(jnp.array(0.2))

# ======================== MCMC step ========================
mcmc_step = mcmc.make_mcmc_step(
    batch_network, device_batch_size, steps=MCMC_STEPS, ndim=2, blocks=1)

# ======================== Burn-in ========================
sharded_key = kfac_jax.utils.make_different_rng_key_on_all_devices(key)

print(f"\nBurn-in: {BURN_IN} MCMC steps ...")
burn_in_step = train_module.make_training_step(
    mcmc_step=mcmc_step, optimizer_step=train_module.null_update)
for t in range(BURN_IN):
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    data, params, *_ = burn_in_step(
        data, params, state=None, key=subkeys, mcmc_width=mcmc_width)
print("Burn-in complete.")

# ======================== VMC with MinSR ========================
print("\n" + "=" * 65)
print(f" Phase VI PINN: Centered Square Bilayer (N={N_ELEC})")
print(f" D_layer={D_LAYER}, L_box={L_BOX:.3f}, D/a={D_LAYER/a_WS:.3f}")
print(f" Coherent state backbone: det_up x det_dn (zeroed NN residual at t=0)")
print(f" PBC Ewald Coulomb, symmetric gauge (R_c={GAUGE_RC}), minSR")
print(f" lr={LR}, delay={LR_DELAY}, clip={CLIP_LOCAL_E}, rcond={MINSR_RCOND}")
print(f" Steps: {VMC_STEPS}, Batch: {BATCH_SIZE}, N_jac: {N_JAC_SAMPLES}")
print("=" * 65)

# Local energy
le_mod_name, le_fn_name = cfg.system.make_local_energy_fn.rsplit(".", 1)
le_mod = importlib.import_module(le_mod_name)
make_le = getattr(le_mod, le_fn_name)
local_energy_fn = make_le(
    f=signed_network, charges=charges, nspins=nspins,
    complex_output=True, use_scan=False,
    **cfg.system.make_local_energy_kwargs)

def lr_schedule(t_):
    return LR * jnp.power(1.0 / (1.0 + t_ / LR_DELAY), LR_DECAY)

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

minsr_state = {'t': kfac_jax.utils.replicate_all_local_devices(
    jnp.zeros([], dtype=jnp.int32))}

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

    if t % 10 == 0 or t == VMC_STEPS - 1:
        msg = (f"  vmc {t:5d} | E {loss_val:+.6f} "
               f"| ewvar {weighted_stats.variance:.6f} "
               f"| std_loc {loc_std:.4f} | pmove {pmove_val:.2f}")
        print(msg)

    if (t + 1) % CKPT_EVERY == 0 or t == VMC_STEPS - 1:
        ckpt_module.save(ckpt_save_path, t + 1, data, params, None, mcmc_width)

vmc_time = time.time() - t0
print(f"\n{'=' * 65}")
print(f" Final  E     = {float(loss[0].real):.6f}")
print(f" VMC time: {vmc_time:.0f}s")
print(f" Phase VI PINN: N={N_ELEC}, D={D_LAYER}, D/a={D_LAYER/a_WS:.3f}")
print(f" L_box={L_BOX:.3f}, nu={NU}, ell_B={ELL_B}")
print(f"{'=' * 65}")
