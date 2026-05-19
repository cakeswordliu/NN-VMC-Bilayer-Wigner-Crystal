"""
Bilayer Wigner Crystal in PBC: N=8 (4up + 4down), square torus.

Switches from disk geometry to periodic boundary conditions to eliminate
finite-size edge effects. Uses Ewald summation for the Coulomb potential
with bilayer-aware real-space term (3D distance for inter-layer pairs).

NO MAGNETIC FIELD — symmetric gauge is incompatible with PBC.
Instead, we drive crystallization via high r_s (strong Coulomb / weak kinetic).
At r_s ~ 35+, 2D electrons spontaneously form a Wigner crystal.

Physics:
  - Square cell: L = sqrt(80*pi) ~ 15.85
  - No magnetic field (free-electron kinetic energy only)
  - Bilayer Ewald: real-space erfc uses r_3D = sqrt(r_xy^2 + d_layer^2)
  - 3D Jastrow: inter-layer cusp at d_layer, not r_xy=0
  - Periodic sin/cos features for the Psiformer
  - Null envelope (no exponential decay for PBC)
  - interaction_energy_scale = 35 (effective r_s ~ 35, deep crystal regime)

Optimizer: KFAC with conservative hyperparameters.
"""

import functools
import importlib
import math
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import kfac_jax
from absl import logging

from periodicwave import base_config, constants, curvature_tags_and_blocks
from periodicwave import envelopes, hamiltonian
from periodicwave import loss as qmc_loss_functions
from periodicwave import mcmc, networks, CustomPsiformer
from periodicwave import train as train_module
from periodicwave import checkpoint as ckpt_module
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
NU           = 1.0 / 5.0   # total filling
ELL_B        = 1.0
B_FIELD      = 0.0          # No magnetic field in PBC
EPSILON      = 1.0
D_LAYER      = 2.38         # Phase III centered square
R_S          = 35.0         # Strong Coulomb → crystal regime

# PBC cell: area = N * 2*pi / nu = 8 * 10*pi = 80*pi
CELL_AREA    = N_ELEC * 2.0 * math.pi / NU
CELL_L       = math.sqrt(CELL_AREA)
LATTICE      = np.eye(2) * CELL_L

print(f"PBC cell: L = {CELL_L:.4f}, area = {CELL_AREA:.2f}")
print(f"Lattice constant a = {CELL_L/2:.4f} (for 2x2 square)")

# ======================== Training ========================
VMC_STEPS        = 5000
BATCH_SIZE       = 2048
MCMC_STEPS       = 10
MCMC_WIDTH_INIT  = 0.2
BURN_IN          = 200

CKPT_DIR         = os.path.join(os.getcwd(), 'ckpts_bilayer_pbc')
CKPT_EVERY       = 1000

# KFAC hyperparameters (conservative)
LR               = 0.1
LR_DELAY         = 10000.0
LR_DECAY         = 1.0
KFAC_DAMPING     = 0.001
KFAC_MIN_DAMPING = 0.001
NORM_CONSTRAINT  = 0.001
CLIP_LOCAL_E     = 5.0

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

cfg.network.complex      = True
cfg.network.determinants = 4
cfg.network.jastrow      = "SIMPLE_EE"
cfg.network.jastrow_kwargs = {
    "ndim": 2,
    "interaction_strength": EPSILON,
    "d_layer": D_LAYER,
}

cfg.batch_size = BATCH_SIZE

cfg.optim.optimizer    = "kfac"
cfg.optim.iterations   = VMC_STEPS
cfg.optim.lr.rate      = LR
cfg.optim.lr.delay     = LR_DELAY
cfg.optim.lr.decay     = LR_DECAY
cfg.optim.reset_if_nan = True
cfg.optim.clip_local_energy = CLIP_LOCAL_E
cfg.optim.clip_median = True
cfg.optim.kfac.damping = KFAC_DAMPING

# ======================== Device bookkeeping ========================
num_devices      = jax.local_device_count()
num_hosts        = jax.device_count() // num_devices
host_batch_size  = BATCH_SIZE // num_hosts
device_batch_size = host_batch_size // num_devices
data_shape       = (num_devices, device_batch_size)
print(f"Devices: {num_devices} | host_batch: {host_batch_size} "
      f"| device_batch: {device_batch_size}")
print(f"System: N={N_ELEC} ({N_UP}up+{N_DOWN}dn), "
      f"d_layer={D_LAYER}, epsilon={EPSILON}, nu={NU}")

nspins  = cfg.system.electrons
atoms   = jnp.stack([jnp.array([0.0, 0.0])])
charges = jnp.array([0.0])

batch_atoms   = kfac_jax.utils.replicate_all_local_devices(
    jnp.tile(atoms[None], [device_batch_size, 1, 1]))
batch_charges = kfac_jax.utils.replicate_all_local_devices(
    jnp.tile(charges[None], [device_batch_size, 1]))

# ======================== Build network (PBC) ========================
# Periodic features: sin/cos Fourier embedding on the torus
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
    num_layers=3, num_heads=8, attn_dim=64, value_dim=64,
    mlp_dim=256, num_perceptrons_per_layer=2,
    use_layer_norm=False, mlp_activation_fct="GELU",
    spin_blind=False,
)

key = jax.random.PRNGKey(42)
key, subkey = jax.random.split(key)
params = network.init(subkey)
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

# Initialize walkers uniformly in the PBC cell
pos = jax.random.uniform(subkey, shape=(host_batch_size, N_ELEC * 2),
                          minval=-CELL_L/2, maxval=CELL_L/2)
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
    jnp.asarray(MCMC_WIDTH_INIT))
sharded_key = kfac_jax.utils.make_different_rng_key_on_all_devices(key)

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
print(f"\nBurn-in: {BURN_IN} MCMC steps ...")
burn_in_step = train_module.make_training_step(
    mcmc_step=mcmc_step, optimizer_step=train_module.null_update)
for t in range(BURN_IN):
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    data, params, *_ = burn_in_step(
        data, params, state=None, key=subkeys, mcmc_width=mcmc_width)
print("Burn-in complete.")

# ================================================================
#  VMC with KFAC — Bilayer PBC
# ================================================================
print("\n" + "=" * 60)
print(f" Bilayer PBC — Ewald, r_s={R_S}, NO magnetic field")
print(f" N={N_ELEC} ({N_UP}up+{N_DOWN}dn), d={D_LAYER}, eps={EPSILON}")
print(f" Cell L={CELL_L:.4f}, area={CELL_AREA:.2f}")
print(f" lr={LR}, delay={LR_DELAY}, damping={KFAC_DAMPING}, clip={CLIP_LOCAL_E}")
print(f" Periodic features, null envelope, 3D Jastrow")
print(f" Steps: 0..{VMC_STEPS}")
print("=" * 60)

# Local energy
le_mod_name, le_fn_name = cfg.system.make_local_energy_fn.rsplit(".", 1)
le_mod = importlib.import_module(le_mod_name)
make_le = getattr(le_mod, le_fn_name)
local_energy_fn = make_le(
    f=signed_network, charges=charges, nspins=nspins,
    complex_output=True, use_scan=False,
    **cfg.system.make_local_energy_kwargs)

evaluate_loss = qmc_loss_functions.make_loss(
    log_network, local_energy_fn,
    clip_local_energy=cfg.optim.clip_local_energy,
    clip_from_median=cfg.optim.clip_median,
    center_at_clipped_energy=cfg.optim.center_at_clip,
    complex_output=True)

def lr_schedule(t_):
    return LR * jnp.power(
        1.0 / (1.0 + t_ / LR_DELAY), LR_DECAY)

val_and_grad = jax.value_and_grad(evaluate_loss, argnums=0, has_aux=True)
kfac_opt = kfac_jax.Optimizer(
    val_and_grad,
    l2_reg=cfg.optim.kfac.l2_reg,
    norm_constraint=NORM_CONSTRAINT,
    value_func_has_aux=True,
    value_func_has_rng=True,
    learning_rate_schedule=lr_schedule,
    curvature_ema=cfg.optim.kfac.cov_ema_decay,
    inverse_update_period=cfg.optim.kfac.invert_every,
    min_damping=KFAC_MIN_DAMPING,
    num_burnin_steps=0,
    register_only_generic=cfg.optim.kfac.register_only_generic,
    estimation_mode="fisher_exact",
    multi_device=True,
    pmap_axis_name=constants.PMAP_AXIS_NAME,
    auto_register_kwargs=dict(
        graph_patterns=curvature_tags_and_blocks.GRAPH_PATTERNS),
)

sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
kfac_state = kfac_opt.init(params, subkeys, data)

vmc_step = train_module.make_kfac_training_step(
    mcmc_step=mcmc_step,
    damping=KFAC_DAMPING,
    optimizer=kfac_opt,
    reset_if_nan=cfg.optim.reset_if_nan)

# ======================== Training loop ========================
ckpt_save_path = ckpt_module.create_save_path(CKPT_DIR)
weighted_stats = None
t0 = time.time()
for t in range(VMC_STEPS):
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    data, params, kfac_state, loss, aux_data, pmove = vmc_step(
        data, params, kfac_state, subkeys, mcmc_width)

    loss_val  = float(loss[0])
    pmove_val = float(pmove[0])
    loc_std   = float(jnp.sqrt(aux_data.variance[0]))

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
print(f" Final  E     = {float(loss[0]):.6f}")
print(f" VMC time: {vmc_time:.0f}s")
print(f" Final  Lz    = {float(Lz[0].real):.2f}")
print(f"{'=' * 60}")
