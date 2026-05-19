"""
Bilayer Wigner Crystal — N=8 (4+4), PBC geometry (Ewald summation).
NO coherent state backbone — pure Psiformer + Jastrow.
D/a = 5.0, NO magnetic field (r_s drives crystallization).

HEX-COMPATIBLE CELL: Lx:Ly = 2:sqrt(3)
  - Lx = sqrt(160*pi/sqrt(3)) ~ 17.04
  - Ly = sqrt(80*pi*sqrt(3)) ~ 14.76
  - Area = 80*pi (unchanged)
"""

import importlib
import math
import os
import time

import jax
import jax.numpy as jnp
import kfac_jax
import numpy as np
from absl import logging

from periodicwave import base_config, constants
from periodicwave import envelopes
from periodicwave import mcmc, networks, CustomPsiformer
from periodicwave import train as train_module
from periodicwave import checkpoint as ckpt_module
from periodicwave import minsr as minsr_module
from periodicwave.pbc import hamiltonian as pbc_hamiltonian
from periodicwave.pbc import feature_layer as pbc_feature_layer
from periodicwave.utils import statistics

logging.set_verbosity(logging.INFO)

import kfac_jax._src.utils.parallel as _kfac_parallel
_kfac_parallel.using_legacy_pmap = lambda: True
print("JAX devices:", jax.devices())
jax.config.update("jax_default_matmul_precision", "float32")

# ======================== Physics ========================
N_ELEC       = 8
N_UP         = 4
N_DOWN       = 4
NU           = 1.0 / 5.0
ELL_B        = 1.0
B_FIELD      = 0.0          # No magnetic field in PBC
EPSILON      = 1.0
R_S          = 35.0         # Strong Coulomb → crystal regime

# PBC cell: area = N * 2*pi / nu = 80*pi
# Hex-compatible: Lx:Ly = 2:sqrt(3)
CELL_AREA    = N_ELEC * 2.0 * math.pi / NU
LX           = math.sqrt(2.0 * CELL_AREA / math.sqrt(3.0))
LY           = math.sqrt(CELL_AREA * math.sqrt(3.0) / 2.0)
LATTICE      = np.array([[LX, 0.0], [0.0, LY]])

# Wigner-Seitz radius and layer separation
a_WS = 1.0 / math.sqrt(math.pi * N_UP / CELL_AREA)
D_LAYER = 5.0 * a_WS  # D/a = 5.0

print(f"PBC hex cell: Lx = {LX:.4f}, Ly = {LY:.4f}, Lx/Ly = {LX/LY:.4f} (target 2/sqrt3 = {2/math.sqrt(3):.4f})")
print(f"area = {CELL_AREA:.2f}, a_WS = {a_WS:.4f}, D_LAYER = {D_LAYER:.4f}, D/a = {D_LAYER/a_WS:.4f}")

# ======================== Training ========================
VMC_STEPS        = 100000
BATCH_SIZE       = 4000
MCMC_STEPS       = 10
BURN_IN          = 200
WALKER_SIGMA     = 0.5
CKPT_EVERY       = 1000

CKPT_DIR = os.path.join(os.getcwd(), 'ckpts_bilayer_N8_pbc_Da5_hex_nocoherent')

LR               = 3e-3
LR_DELAY         = 100000.0
LR_DECAY         = 1.0
CLIP_LOCAL_E     = 2.0
MINSR_RCOND      = 1e-4
N_JAC_SAMPLES    = 64

# ======================== Config ========================
cfg = base_config.default()
cfg.system.electrons   = (N_UP, N_DOWN)
cfg.system.ndim        = 2
cfg.system.pbc_lattice = jnp.array(LATTICE)

cfg.system.make_local_energy_fn = "periodicwave.pbc.hamiltonian.local_energy"
cfg.system.make_local_energy_kwargs = {
    "lattice": jnp.array(LATTICE),
    "potential_type": "BilayerCoulomb",
    "potential_kwargs": {
        "d_layer": D_LAYER,
        "interaction_energy_scale": R_S,
    },
    "kinetic_kwargs": {
        "laplacian_method": "folx",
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

# ======================== Build network (PBC, NO coherent state) ========================
pbc_lattice = jnp.array(LATTICE)
feature_layer = pbc_feature_layer.make_pbc_feature_layer(
    natoms=1, nspins=nspins, ndim=2,
    lattice=pbc_lattice, include_r_ae=False)

# Null envelope for PBC (no exponential decay)
envelope = envelopes.make_null_envelope()

network = CustomPsiformer.make_fermi_net(
    nspins, charges, ndim=2, determinants=4,
    envelope=envelope, feature_layer=feature_layer,
    jastrow="SIMPLE_EE",
    jastrow_kwargs={"ndim": 2, "interaction_strength": EPSILON, "d_layer": D_LAYER},
    complex_output=True, bias_orbitals=False,
    pbc_lattice=pbc_lattice,
    num_layers=2, num_heads=4, attn_dim=32, value_dim=32,
    mlp_dim=128, num_perceptrons_per_layer=2,
    use_layer_norm=False, mlp_activation_fct="GELU",
    spin_blind=False,
    # NO coherent_state args — pure NN
)

key = jax.random.PRNGKey(42)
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

# ======================== Walkers (uniform in cell) ========================
key, subkey = jax.random.split(key)
subkey = jax.random.fold_in(subkey, jax.process_index())

# Initialize uniformly in the rectangular cell
pos_x = jax.random.uniform(subkey, shape=(host_batch_size, N_ELEC), minval=-LX/2, maxval=LX/2)
key, subkey = jax.random.split(key)
pos_y = jax.random.uniform(subkey, shape=(host_batch_size, N_ELEC), minval=-LY/2, maxval=LY/2)
pos = jnp.concatenate([pos_x[:,:,None], pos_y[:,:,None]], axis=-1).reshape(host_batch_size, -1)

spins_all = jnp.concatenate([jnp.ones(N_UP), -jnp.ones(N_DOWN)])
spins_batch = jnp.tile(spins_all[None], [host_batch_size, 1])
pos   = kfac_jax.utils.broadcast_all_local_devices(
    jnp.reshape(pos, data_shape + (-1,)))
spins = kfac_jax.utils.broadcast_all_local_devices(
    jnp.reshape(spins_batch, data_shape + (-1,)))
data = networks.FermiNetData(
    positions=pos, spins=spins,
    atoms=batch_atoms, charges=batch_charges)
mcmc_width = kfac_jax.utils.replicate_all_local_devices(
    jnp.asarray(0.2))
sharded_key = kfac_jax.utils.make_different_rng_key_on_all_devices(key)

# ======================== MCMC + Burn-in ========================
mcmc_step = mcmc.make_mcmc_step(
    batch_network, device_batch_size,
    steps=MCMC_STEPS, ndim=2, blocks=1)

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
print(f" Bilayer PBC (HEX CELL) — Ewald, r_s={R_S}, NO magnetic field")
print(f" N={N_ELEC} ({N_UP}up+{N_DOWN}dn), D={D_LAYER:.4f}, D/a=5.0")
print(f" Cell Lx={LX:.4f}, Ly={LY:.4f}, area={CELL_AREA:.2f}")
print(f" NO coherent state — pure Psiformer + Jastrow")
print(f" lr={LR}, delay={LR_DELAY}, steps={VMC_STEPS}")
print("=" * 65)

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
    mcmc_step=mcmc_step, log_network=log_network,
    signed_network=signed_network, local_energy_fn=local_energy_fn,
    lr_schedule=lr_schedule, clip_local_energy=CLIP_LOCAL_E,
    clip_from_median=True, complex_output=True, rcond=MINSR_RCOND,
    reset_if_nan=True, n_jac_samples=N_JAC_SAMPLES,
)

minsr_state = {'t': kfac_jax.utils.replicate_all_local_devices(
    jnp.zeros([], dtype=jnp.int32))}

ckpt_save_path = ckpt_module.create_save_path(CKPT_DIR)
weighted_stats = None
t0 = time.time()

for t in range(VMC_STEPS):
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    data, params, minsr_state, loss, aux_data, pmove = vmc_step(
        data, params, minsr_state, subkeys, mcmc_width)
    loss_val = float(loss[0].real)
    pmove_val = float(pmove[0])
    loc_std = float(jnp.sqrt(aux_data.variance[0].real))
    weighted_stats = statistics.exponentialy_weighted_stats(
        alpha=0.1, observation=loss_val, previous_stats=weighted_stats)
    if t % 100 == 0 and t > 0:
        if pmove_val > 0.55: mcmc_width = mcmc_width * 1.1
        elif pmove_val < 0.50: mcmc_width = mcmc_width * 0.9
    if t % 10 == 0 or t == VMC_STEPS - 1:
        msg = (f"  vmc {t:5d} | E {loss_val:+.6f} "
               f"| ewvar {weighted_stats.variance:.6f} "
               f"| std_loc {loc_std:.4f} | pmove {pmove_val:.2f}")
        print(msg)
    if (t + 1) % CKPT_EVERY == 0 or t == VMC_STEPS - 1:
        ckpt_module.save(ckpt_save_path, t + 1, data, params, None, mcmc_width)

vmc_time = time.time() - t0
print(f"\n{'=' * 65}")
print(f" Final E = {float(loss[0].real):.6f}")
print(f" VMC time: {vmc_time:.0f}s")
print(f" N=8, nu={NU}, PBC HEX CELL, D={D_LAYER:.4f}, D/a=5.0, r_s={R_S}")
print(f" Lx={LX:.4f}, Ly={LY:.4f}, Lx/Ly={LX/LY:.4f}")
print(f" NO coherent state — pure Psiformer + Jastrow")
print(f"{'=' * 65}")
