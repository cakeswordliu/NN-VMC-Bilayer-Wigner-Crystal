"""
Bilayer Wigner Crystal — N=8 (4+4), DISK geometry (no PBC).
LEARNABLE coherent state lattice sites, D/a = 0.4.
Initialized as CENTERED RHOMBIC (Phase IV) — optimizer free to refine.
Higher lr=0.005 with shorter delay=60k to let sites explore.

Phase IV: centered rhombic lattice.
  - Up layer: rhombic unit cell (angle ~75°, between hex 60° and square 90°)
  - Down layer: offset to center of rhombic cell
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
from periodicwave.utils import statistics
from periodicwave.bilayer_coherent_state import ELL_B

logging.set_verbosity(logging.INFO)

import kfac_jax._src.utils.parallel as _kfac_parallel
_kfac_parallel.using_legacy_pmap = lambda: True
print("JAX devices:", jax.devices())
jax.config.update("jax_default_matmul_precision", "float32")

N_ELEC = 8; N_UP = 4; N_DOWN = 4
EPSILON = 1.0; B_FIELD = 1.0
NU = 1.0 / 5.0
DISK_SEP = 0.1  # disk-plane separation in ell_B

TOTAL_AREA = N_ELEC * 2.0 * math.pi * ELL_B**2 / NU
L_BOX = math.sqrt(TOTAL_AREA)  # reference length (not used as PBC box)
a_WS = 1.0 / math.sqrt(math.pi * N_UP / L_BOX**2)
D_LAYER = 0.4 * a_WS  # D/a = 0.4

print(f"nu={NU}, L_BOX(ref)={L_BOX:.3f}, a_WS={a_WS:.4f}")
print(f"D_LAYER={D_LAYER:.4f}, D/a={D_LAYER/a_WS:.4f}")

# ======================== Initial lattice sites (centered rhombic — Phase IV) ========================
# Rhombic lattice: two primitive vectors a1, a2 with |a1|=|a2|=a, angle theta between them.
# Phase IV has theta between 60° (hex) and 90° (square). Use ~75° as starting point.
RHOMBIC_ANGLE_DEG = 75.0
theta = math.radians(RHOMBIC_ANGLE_DEG)

# Lattice constant: area per particle = TOTAL_AREA / N_UP
# Rhombic unit cell area = a^2 * sin(theta), need 2x2 = 4 sites → 4 cells
# So a^2 * sin(theta) = TOTAL_AREA / N_UP
a_rhomb = math.sqrt((TOTAL_AREA / N_UP) / math.sin(theta))

# Primitive vectors
a1 = np.array([a_rhomb, 0.0])
a2 = np.array([a_rhomb * math.cos(theta), a_rhomb * math.sin(theta)])

# 2x2 grid of rhombic sites for up layer
R_UP_init = np.array([
    0*a1 + 0*a2,
    1*a1 + 0*a2,
    0*a1 + 1*a2,
    1*a1 + 1*a2,
])
# Center at origin for disk geometry
R_UP_init -= R_UP_init.mean(axis=0)

# Down layer: offset to center of rhombic unit cell
delta_rhomb = 0.5 * (a1 + a2)
R_DOWN_init = R_UP_init + delta_rhomb

print(f"Rhombic angle={RHOMBIC_ANGLE_DEG}°, a_rhomb={a_rhomb:.4f}")
print(f"a1={a1.round(4)}, a2={a2.round(4)}")
print(f"delta_rhomb={delta_rhomb.round(4)}")
print(f"Initial R_up (centered):\n{R_UP_init}")
print(f"Initial R_down (centered):\n{R_DOWN_init}")

# ======================== Training ========================
VMC_STEPS = 150000; BATCH_SIZE = 4000; MCMC_STEPS = 10; BURN_IN = 100
WALKER_SIGMA = 0.5; CKPT_EVERY = 1000

CKPT_DIR = os.path.join(os.getcwd(), 'ckpts_bilayer_N8_disk_Da04_rhombic_learnable')

# Higher lr + shorter delay to let sites explore more freely
LR = 5e-3; LR_DELAY = 60000.0; LR_DECAY = 1.0
CLIP_LOCAL_E = 2.0; MINSR_RCOND = 1e-4; N_JAC_SAMPLES = 64

# ======================== Config ========================
cfg = base_config.default()
cfg.system.electrons = (N_UP, N_DOWN); cfg.system.ndim = 2
cfg.system.pbc_lattice = None  # NO PBC — disk geometry
cfg.system.make_local_energy_fn = "periodicwave.pbc.hamiltonian.local_energy"
cfg.system.make_local_energy_kwargs = {
    "lattice": None,
    "potential_type": "BilayerDiskCoulomb",
    "potential_kwargs": {
        "n_elec": N_ELEC,
        "d_layer": D_LAYER,
        "epsilon": EPSILON,
        "nu": NU,
        "ell_B": ELL_B,
        "disk_sep": DISK_SEP,
    },
    "kinetic_kwargs": {
        "laplacian_method": "folx",
        "magnetic_field": B_FIELD,
    },
}
cfg.batch_size = BATCH_SIZE

num_devices = jax.local_device_count()
device_batch_size = BATCH_SIZE // num_devices
data_shape = (num_devices, device_batch_size)
print(f"Devices: {num_devices} | device_batch: {device_batch_size}")

nspins = (N_UP, N_DOWN)
atoms = jnp.stack([jnp.array([0.0, 0.0])]); charges = jnp.array([0.0])
batch_atoms = kfac_jax.utils.replicate_all_local_devices(
    jnp.tile(atoms[None], [device_batch_size, 1, 1]))
batch_charges = kfac_jax.utils.replicate_all_local_devices(
    jnp.tile(charges[None], [device_batch_size, 1]))

# ======================== Build network with LEARNABLE sites ========================
feature_layer = networks.make_ferminet_features(natoms=1, nspins=nspins, ndim=2)
envelope = envelopes.make_isotropic_envelope()

network = CustomPsiformer.make_fermi_net(
    nspins, charges, ndim=2, determinants=4,
    envelope=envelope, feature_layer=feature_layer,
    jastrow="SIMPLE_EE",
    jastrow_kwargs={"ndim": 2, "interaction_strength": EPSILON,
                    "d_layer": D_LAYER},
    complex_output=True, bias_orbitals=False, pbc_lattice=None,
    num_layers=2, num_heads=4, attn_dim=32, value_dim=32,
    mlp_dim=128, num_perceptrons_per_layer=2,
    use_layer_norm=False, mlp_activation_fct="GELU",
    spin_blind=False,
    coherent_state_R_up=jnp.array(R_UP_init),
    coherent_state_R_down=jnp.array(R_DOWN_init),
    coherent_state_ell_B=ELL_B,
    zero_init_output=False,
)

key = jax.random.PRNGKey(42)
key, init_key = jax.random.split(key)
params = network.init(init_key)
params = kfac_jax.utils.replicate_all_local_devices(params)

signed_network = network.apply
logabs_network = lambda *a, **kw: signed_network(*a, **kw)[1]
batch_network = jax.vmap(logabs_network, in_axes=(None,0,0,0,0), out_axes=0)

def log_network(*a, **kw):
    phase, mag = signed_network(*a, **kw)
    return mag + 1.j * phase

# ======================== Walker init at lattice sites ========================
key, pos_key = jax.random.split(key)
R_all = jnp.concatenate([jnp.array(R_UP_init), jnp.array(R_DOWN_init)], axis=0)
centers = R_all.reshape(-1)
noise = jax.random.normal(pos_key, (BATCH_SIZE, N_ELEC * 2)) * WALKER_SIGMA
init_positions = centers[None, :] + noise

spin_up = jnp.ones(N_UP); spin_down = -jnp.ones(N_DOWN)
spins_1d = jnp.concatenate([spin_up, spin_down])
init_spins = jnp.tile(spins_1d[None], [BATCH_SIZE, 1])

data = networks.FermiNetData(
    positions=init_positions.reshape(data_shape + (N_ELEC * 2,)),
    spins=init_spins.reshape(data_shape + (N_ELEC,)),
    atoms=batch_atoms, charges=batch_charges,
)
mcmc_width = kfac_jax.utils.replicate_all_local_devices(jnp.array(0.2))

# ======================== MCMC + Burn-in ========================
mcmc_step = mcmc.make_mcmc_step(
    batch_network, device_batch_size, steps=MCMC_STEPS, ndim=2, blocks=1)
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
print(f" N=8 nu={NU} DISK GEOMETRY, LEARNABLE SITES")
print(f" D={D_LAYER:.4f}, D/a={D_LAYER/a_WS:.3f}")
print(f" Initial: centered rhombic (Phase IV, angle={RHOMBIC_ANGLE_DEG}°)")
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
        if t % 1000 == 0:
            R_up_now = params['coherent_sites']['R_up'][0]
            R_dn_now = params['coherent_sites']['R_down'][0]
            msg += f"\n    R_up={np.array(R_up_now).round(2).tolist()}"
            msg += f"\n    R_dn={np.array(R_dn_now).round(2).tolist()}"
        print(msg)
    if (t + 1) % CKPT_EVERY == 0 or t == VMC_STEPS - 1:
        ckpt_module.save(ckpt_save_path, t + 1, data, params, None, mcmc_width)

vmc_time = time.time() - t0
R_up_final = params['coherent_sites']['R_up'][0]
R_dn_final = params['coherent_sites']['R_down'][0]
print(f"\n{'=' * 65}")
print(f" Final E = {float(loss[0].real):.6f}")
print(f" VMC time: {vmc_time:.0f}s")
print(f" N=8, nu={NU}, DISK, D={D_LAYER:.4f}, D/a={D_LAYER/a_WS:.3f}")
print(f" Init: centered rhombic (Phase IV, angle={RHOMBIC_ANGLE_DEG}°)")
print(f" Final R_up:\n{np.array(R_up_final).round(4)}")
print(f" Final R_down:\n{np.array(R_dn_final).round(4)}")
print(f"{'=' * 65}")
