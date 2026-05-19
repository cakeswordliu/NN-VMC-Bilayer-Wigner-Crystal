"""
Bilayer Wigner Crystal — Phase V: Staggered Hexagonal (N=12, 6+6)

Target: Large layer separation D/a ~ 1, where each layer forms a hexagonal
Wigner crystal and inter-layer repulsion staggers the two hexagons.
Reference: Narasimhan & Ho, Phys. Rev. B 52, 12291 (1995)

Mixed-Topology approach:
  - Kinetic / A-field: Pure Euclidean symmetric gauge (no PBC wrapping)
  - Coulomb & Jastrow: Trigonometric smooth MIC for periodic images
  - Gauge screening at R_c=15 for VRAM safety

Optimizer: minSR (no pretraining, random init)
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
N_ELEC       = 12
N_UP         = 6
N_DOWN       = 6
NU           = 1.0 / 5.0
ELL_B        = 1.0
B_FIELD      = 1.0
EPSILON      = 1.0
D_LAYER      = 6.8         # Target D/a ~ 1 for Phase V
SOFTENING    = 1e-5

# Box size: area = N_total * 2*pi*ell_B^2 / nu
import math
L_BOX        = math.sqrt(N_ELEC * 2 * math.pi * ELL_B**2 / NU)
print(f"L_BOX = {L_BOX:.4f}")

# Wigner-Seitz radius per layer
n_density_layer = N_UP / L_BOX**2
a_WS = 1.0 / math.sqrt(math.pi * n_density_layer)
print(f"a_WS = {a_WS:.4f}, D/a = {D_LAYER / a_WS:.4f}")

# Gauge screening: well outside the crystal but prevents |A|^2 blowup
GAUGE_RC     = 15.0

# ======================== Training ========================
VMC_STEPS        = 50000
BATCH_SIZE       = 6000
MCMC_STEPS       = 10
MCMC_WIDTH_INIT  = 0.3
BURN_IN          = 200

CKPT_DIR         = os.path.join(os.getcwd(), 'ckpts_bilayer_phase5')
CKPT_EVERY       = 1000

# MinSR hyperparameters
LR               = 0.003
LR_DELAY         = 20000.0
LR_DECAY         = 1.0
CLIP_LOCAL_E     = 3.0
MINSR_RCOND      = 1e-4
N_JAC_SAMPLES    = 64       # Reduced for 8GB VRAM safety

# ======================== Config ========================
cfg = base_config.default()
cfg.system.electrons   = (N_UP, N_DOWN)
cfg.system.ndim        = 2
cfg.system.pbc_lattice = None    # No PBC for kinetic (Euclidean gauge)

cfg.system.make_local_energy_fn = "periodicwave.pbc.hamiltonian.local_energy"
cfg.system.make_local_energy_kwargs = {
    "lattice": None,
    "potential_type": "BilayerMICCoulomb",
    "potential_kwargs": {
        "n_elec": N_ELEC, "d_layer": D_LAYER,
        "L_box": L_BOX, "epsilon": EPSILON,
        "softening_eps": SOFTENING,
    },
    "kinetic_kwargs": {
        "laplacian_method": "folx",
        "magnetic_field": B_FIELD,
        "gauge_screening_Rc": GAUGE_RC,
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
# Reduced architecture for 8GB VRAM
feature_layer = networks.make_ferminet_features(
    natoms=1, nspins=nspins, ndim=2)
envelope = envelopes.make_isotropic_envelope()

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
    complex_output=True, bias_orbitals=False, pbc_lattice=None,
    num_layers=2, num_heads=4, attn_dim=32, value_dim=32,
    mlp_dim=128, num_perceptrons_per_layer=2,
    use_layer_norm=False, mlp_activation_fct="GELU",
    spin_blind=False,
)

# ======================== Initialize from scratch ========================
key = jax.random.PRNGKey(137)
key, init_key = jax.random.split(key)
params = network.init(init_key)
params = kfac_jax.utils.replicate_all_local_devices(params)

signed_network = network.apply
logabs_network = lambda *a, **kw: signed_network(*a, **kw)[1]
batch_network  = jax.vmap(logabs_network,
                          in_axes=(None, 0, 0, 0, 0), out_axes=0)

def log_network(*a, **kw):
    phase, mag = signed_network(*a, **kw)
    return mag + 1.j * phase

# ======================== Initialize walkers ========================
# Spread walkers in a grid-like pattern across the box
key, pos_key = jax.random.split(key)
init_positions = jax.random.normal(pos_key, (BATCH_SIZE, N_ELEC * 2)) * 2.0
# Center walkers and give them some spread across the box
init_positions = init_positions.reshape(BATCH_SIZE, N_ELEC, 2)
# Place electrons roughly on a ring of radius ~ L/4
angles = jnp.linspace(0, 2*jnp.pi, N_ELEC, endpoint=False)
ring_radius = L_BOX / 4.0
centers = jnp.stack([ring_radius * jnp.cos(angles),
                     ring_radius * jnp.sin(angles)], axis=-1)
init_positions = init_positions * 0.5 + centers[None, :, :]
init_positions = init_positions.reshape(BATCH_SIZE, N_ELEC * 2)

# Build spins: [+1]*N_UP + [-1]*N_DOWN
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

mcmc_width = kfac_jax.utils.replicate_all_local_devices(
    jnp.array(MCMC_WIDTH_INIT))

# ======================== MCMC + L_z ========================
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
sharded_key = kfac_jax.utils.make_different_rng_key_on_all_devices(key)

print(f"\nBurn-in: {BURN_IN} MCMC steps ...")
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
print(f" Phase V: Staggered Hexagonal Bilayer (N={N_ELEC})")
print(f" D_layer={D_LAYER}, L_box={L_BOX:.2f}, D/a={D_LAYER/a_WS:.2f}")
print(f" lr={LR}, delay={LR_DELAY}, clip={CLIP_LOCAL_E}, rcond={MINSR_RCOND}")
print(f" Gauge screening R_c={GAUGE_RC}")
print(f" Steps: {VMC_STEPS}, Batch: {BATCH_SIZE}")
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

# MinSR state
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
        if t % 100 == 0 or t == VMC_STEPS - 1:
            Lz = compute_Lz(params, data)
            msg += f" | Lz {float(Lz[0].real):.2f}"
        print(msg)

    if (t + 1) % CKPT_EVERY == 0 or t == VMC_STEPS - 1:
        ckpt_module.save(ckpt_save_path, t + 1, data, params,
                         None, mcmc_width)

vmc_time = time.time() - t0
Lz = compute_Lz(params, data)
print(f"\n{'=' * 60}")
print(f" Final  E     = {float(loss[0].real):.6f}")
print(f" VMC time: {vmc_time:.0f}s")
print(f" Final  Lz    = {float(Lz[0].real):.2f}")
print(f" Phase V: N={N_ELEC}, D={D_LAYER}, D/a={D_LAYER/a_WS:.2f}")
print(f"{'=' * 60}")
