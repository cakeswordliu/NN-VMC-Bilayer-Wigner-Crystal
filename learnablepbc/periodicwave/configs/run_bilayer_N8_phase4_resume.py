"""
N=8 D/a=0.25 — Resume from step 50k, run 20k more steps.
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
from periodicwave.bilayer_coherent_state import make_log_psi_base, ELL_B, NU

logging.set_verbosity(logging.INFO)

import kfac_jax._src.utils.parallel as _kfac_parallel
_kfac_parallel.using_legacy_pmap = lambda: True
print("JAX devices:", jax.devices())
jax.config.update("jax_default_matmul_precision", "float32")

N_ELEC = 8; N_UP = 4; N_DOWN = 4
EPSILON = 1.0; B_FIELD = 1.0; GAUGE_RC = 15.0
D_LAYER = 2.38

TOTAL_AREA = N_ELEC * 2.0 * math.pi * ELL_B**2 / NU
L_BOX = math.sqrt(TOTAL_AREA)
a_WS = 1.0 / math.sqrt(math.pi * N_UP / L_BOX**2)
pbc_lattice = jnp.eye(2) * L_BOX

CKPT_DIR = os.path.join(os.getcwd(), 'ckpts_bilayer_N8_phase3')
RESUME_CKPT = os.path.join(CKPT_DIR, 'qmcjax_ckpt_070001.npz')
print(f"Resuming from: {RESUME_CKPT}")
t_restore, data, params, _, mcmc_width = ckpt_module.restore(RESUME_CKPT)
print(f"Restored step: {t_restore}")

VMC_STEPS = 20000; BATCH_SIZE = 4000; MCMC_STEPS = 10; BURN_IN = 100
CKPT_EVERY = 1000
LR = 3e-3; LR_DELAY = 30000.0; LR_DECAY = 1.0
CLIP_LOCAL_E = 2.0; MINSR_RCOND = 1e-4; N_JAC_SAMPLES = 64

cfg = base_config.default()
cfg.system.electrons = (N_UP, N_DOWN); cfg.system.ndim = 2
cfg.system.pbc_lattice = pbc_lattice
cfg.system.make_local_energy_fn = "periodicwave.pbc.hamiltonian.local_energy"
cfg.system.make_local_energy_kwargs = {
    "lattice": pbc_lattice,
    "potential_type": "BilayerCoulomb",
    "potential_kwargs": {"d_layer": D_LAYER, "interaction_energy_scale": EPSILON},
    "kinetic_kwargs": {"laplacian_method": "folx", "magnetic_field": B_FIELD,
                       "gauge_screening_Rc": GAUGE_RC},
}
cfg.batch_size = BATCH_SIZE

num_devices = jax.local_device_count()
device_batch_size = BATCH_SIZE // num_devices
print(f"Devices: {num_devices} | device_batch: {device_batch_size}")

nspins = (N_UP, N_DOWN)
atoms = jnp.stack([jnp.array([0.0, 0.0])]); charges = jnp.array([0.0])

half = L_BOX / 2.0
R_UP_np = np.array([[0.0,0.0],[half,0.0],[0.0,half],[half,half]])
shift = L_BOX / 4.0
R_DOWN_np = (R_UP_np + np.array([shift, shift])) % L_BOX
R_UP = jnp.array(R_UP_np); R_DOWN = jnp.array(R_DOWN_np)

log_psi_base_fn = make_log_psi_base(R_UP, R_DOWN, ELL_B)
feature_layer = networks.make_ferminet_features(natoms=1, nspins=nspins, ndim=2)
envelope = envelopes.make_isotropic_envelope()

network = CustomPsiformer.make_fermi_net(
    nspins, charges, ndim=2, determinants=4,
    envelope=envelope, feature_layer=feature_layer,
    jastrow="SIMPLE_EE",
    jastrow_kwargs={"ndim": 2, "interaction_strength": EPSILON,
                    "d_layer": D_LAYER, "mic_box_L": L_BOX},
    complex_output=True, bias_orbitals=False, pbc_lattice=None,
    num_layers=2, num_heads=4, attn_dim=32, value_dim=32,
    mlp_dim=128, num_perceptrons_per_layer=2,
    use_layer_norm=False, mlp_activation_fct="GELU",
    spin_blind=False, log_psi_base=log_psi_base_fn, zero_init_output=False,
)

signed_network = network.apply
logabs_network = lambda *a, **kw: signed_network(*a, **kw)[1]
batch_network = jax.vmap(logabs_network, in_axes=(None,0,0,0,0), out_axes=0)

def log_network(*a, **kw):
    phase, mag = signed_network(*a, **kw)
    return mag + 1.j * phase

mcmc_step = mcmc.make_mcmc_step(
    batch_network, device_batch_size, steps=MCMC_STEPS, ndim=2, blocks=1)

key = jax.random.PRNGKey(137 + t_restore)
sharded_key = kfac_jax.utils.make_different_rng_key_on_all_devices(key)

print(f"\nBurn-in: {BURN_IN} MCMC steps ...")
burn_in_step = train_module.make_training_step(
    mcmc_step=mcmc_step, optimizer_step=train_module.null_update)
for t in range(BURN_IN):
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    data, params, *_ = burn_in_step(
        data, params, state=None, key=subkeys, mcmc_width=mcmc_width)
print("Burn-in complete.")

print("\n" + "=" * 65)
print(f" N=8 D/a=0.25 Resume: step {t_restore} + {VMC_STEPS}")
print(f" D={D_LAYER}, lr={LR}, delay={LR_DELAY}")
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
    global_step = t_restore + t
    if t % 10 == 0 or t == VMC_STEPS - 1:
        print(f"  vmc {global_step:6d} | E {loss_val:+.6f} "
              f"| ewvar {weighted_stats.variance:.6f} "
              f"| std_loc {loc_std:.4f} | pmove {pmove_val:.2f}")
    if (t + 1) % CKPT_EVERY == 0 or t == VMC_STEPS - 1:
        ckpt_module.save(ckpt_save_path, global_step + 1, data, params,
                         None, mcmc_width)

vmc_time = time.time() - t0
print(f"\n{'=' * 65}")
print(f" Final E = {float(loss[0].real):.6f}")
print(f" Steps {t_restore}→{t_restore + VMC_STEPS}, time={vmc_time:.0f}s")
print(f" N=8, D={D_LAYER}, D/a={D_LAYER/a_WS:.3f}")
print(f"{'=' * 65}")
