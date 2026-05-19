"""
Resume bilayer screened-gauge training from ckpt_004000.

Massive deceleration:
  lr=0.005, delay=5000, damping=0.05, clip=3.0, 10000 steps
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
from periodicwave.pbc import hamiltonian as pbc_hamiltonian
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
B_FIELD      = 1.0
DISK_SEP     = 0.1
EPSILON      = 1.0
D_LAYER      = 2.38
SOFTENING    = 1e-6
GAUGE_RC     = 10.0

# ======================== Resume ========================
RESTORE_FILE = os.path.join(os.getcwd(),
    'ckpts_bilayer_screened', 'qmcjax_ckpt_004000.npz')

# ======================== Training (decelerated) ========================
VMC_STEPS        = 10000
BATCH_SIZE       = 2048
MCMC_STEPS       = 10
MCMC_WIDTH_INIT  = 0.2
BURN_IN          = 100

CKPT_DIR         = os.path.join(os.getcwd(), 'ckpts_bilayer_screened')
CKPT_EVERY       = 1000

# KFAC hyperparameters — massive deceleration
LR               = 0.002
LR_DELAY         = 5000.0
LR_DECAY         = 1.0
KFAC_DAMPING     = 0.05
KFAC_MIN_DAMPING = 0.05
NORM_CONSTRAINT  = 0.001
CLIP_LOCAL_E     = 3.0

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
        "gauge_screening_Rc": GAUGE_RC,
    },
}

cfg.network.complex      = True
cfg.network.determinants = 4
cfg.network.jastrow      = "SIMPLE_EE"
cfg.network.jastrow_kwargs = {"ndim": 2, "interaction_strength": EPSILON, "d_layer": D_LAYER}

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
    complex_output=True, bias_orbitals=False,
    pbc_lattice=None,
    num_layers=3, num_heads=8, attn_dim=64, value_dim=64,
    mlp_dim=256, num_perceptrons_per_layer=2,
    use_layer_norm=False, mlp_activation_fct="GELU",
    spin_blind=False,
)

# ======================== Restore checkpoint ========================
print(f"\nRestoring from: {RESTORE_FILE}")
t_start, data, params, _opt_state, mcmc_width = ckpt_module.restore(
    RESTORE_FILE, batch_size=BATCH_SIZE)
print(f"Restored at iteration {t_start} (will run {VMC_STEPS} more steps)")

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
#  VMC with KFAC — Resumed, Decelerated
# ================================================================
print("\n" + "=" * 60)
print(f" Bilayer Disk — RESUMED from ckpt {t_start}")
print(f" Massive deceleration: lr={LR}, delay={LR_DELAY}, damping={KFAC_DAMPING}")
print(f" clip={CLIP_LOCAL_E}, steps={VMC_STEPS}")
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

    # Label steps with global iteration count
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
print(f" Final  E     = {float(loss[0]):.6f}")
print(f" VMC time: {vmc_time:.0f}s")
print(f" Final  Lz    = {float(Lz[0].real):.2f}")
print(f" Global iters = {t_start} -> {t_start + VMC_STEPS}")
print(f"{'=' * 60}")
