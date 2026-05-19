"""
Bilayer Centered Square (Phase III): N=8 (4up + 4down), disk geometry.

ENGINE: minSR (minimum-step Stochastic Reconfiguration)
- Replaces KFAC which catastrophically fails in the Wigner crystal regime
- Uses CG to solve the natural gradient: S @ delta = grad
- S = quantum geometric tensor (Fisher matrix of log psi)

Physics: 3D Jastrow fix for inter-layer pairs.
"""

import functools
import importlib
import os
import time

import jax
import jax.numpy as jnp
import jax.flatten_util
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

# Patch kfac_jax for pmap compatibility with JAX 0.6.x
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
EPSILON      = 1.0          # unscreened Coulomb
D_LAYER      = 2.38         # D/a = 0.3, a = 7.93 => Phase III
SOFTENING    = 1e-6         # prevent literal 1/0, nothing more

# ======================== Training ========================
VMC_STEPS        = 10000
BATCH_SIZE       = 2048
MCMC_STEPS       = 10
MCMC_WIDTH_INIT  = 0.2
BURN_IN          = 200

CKPT_DIR         = os.path.join(os.getcwd(), 'ckpts_bilayer_minsr')
CKPT_EVERY       = 2000

# minSR hyperparameters
LR               = 1e-3
DAMPING          = 1e-3
CG_MAXITER       = 50
CLIP_LOCAL_E     = 5.0

# ======================== Config (for loss function) ========================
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

key = jax.random.PRNGKey(42)
key, subkey = jax.random.split(key)
params = network.init(subkey)
params = kfac_jax.utils.replicate_all_local_devices(params)

signed_network = network.apply
logabs_network = lambda *a, **kw: signed_network(*a, **kw)[1]
batch_network  = jax.vmap(logabs_network,
                          in_axes=(None, 0, 0, 0, 0), out_axes=0)

def log_network(*a, **kw):
    """Returns log|psi| + i*phase (complex log of the wavefunction)."""
    phase, mag = signed_network(*a, **kw)
    return mag + 1.j * phase

# ======================== Walkers (random Gaussian init) ========================
key, subkey = jax.random.split(key)
subkey = jax.random.fold_in(subkey, jax.process_index())

pos, spins = train_module.init_electrons_gaussian(
    subkey, nspins=nspins, ndim=2,
    batch_size=host_batch_size, init_width=2.0)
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
#  minSR: Stochastic Reconfiguration with CG solver
# ================================================================
print("\n" + "=" * 60)
print(f" Bilayer Centered Square — minSR Engine")
print(f" N={N_ELEC} ({N_UP}up+{N_DOWN}dn), d={D_LAYER}, eps={EPSILON}")
print(f" lr={LR}, damping={DAMPING}, CG_maxiter={CG_MAXITER}, clip={CLIP_LOCAL_E}")
print(f" 3D Jastrow: inter-layer r = sqrt(r_xy^2 + d_layer^2)")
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
    clip_local_energy=CLIP_LOCAL_E,
    clip_from_median=True,
    center_at_clipped_energy=True,
    complex_output=True)

loss_and_grad = jax.value_and_grad(evaluate_loss, argnums=0, has_aux=True)

# ======================== minSR step (pmap'd) ========================

@functools.partial(constants.pmap, donate_argnums=(0,))
def minsr_step(data, params, key, mcmc_width):
    """One step of minSR: MCMC + gradient + QGT-CG solve + param update."""
    # 1. MCMC
    data, pmove = mcmc_step(params, data, key, mcmc_width)

    # 2. Energy gradient (clipped)
    (loss, aux_data), grad = loss_and_grad(params, key, data)
    grad = constants.pmean(grad)

    # 3. QGT-CG solve: find delta s.t. (S + damping*I) @ delta = grad
    #    S_kl = Re[<O_k* O_l> - <O_k*><O_l>]  (quantum geometric tensor)
    #    O_ki = d log psi(x_i) / d theta_k

    def log_psi_batch(p):
        return jax.vmap(log_network, in_axes=(None, 0, 0, 0, 0))(
            p, data.positions, data.spins, data.atoms, data.charges)

    N = data.positions.shape[0]  # device batch size

    # Pre-compute VJP (stores forward-pass residuals once)
    _, vjp_fn = jax.vjp(log_psi_batch, params)

    # Flatten params for CG
    grad_flat, unravel_fn = jax.flatten_util.ravel_pytree(grad)

    def qgt_matvec(v_flat):
        """Compute (S + damping*I) @ v using JVP + VJP."""
        v = unravel_fn(v_flat)
        # JVP: O @ v for each sample (forward-mode)
        _, Ov = jax.jvp(log_psi_batch, (params,), (v,))
        # Center: subtract mean to get covariance
        Ov_centered = Ov - jnp.mean(Ov)
        # VJP: S @ v = Re[(1/N) J^H @ Ov_centered]
        Sv = vjp_fn(Ov_centered / N)[0]
        # Add diagonal damping
        Sv_damped = jax.tree.map(lambda s, vi: s + DAMPING * vi, Sv, v)
        result_flat, _ = jax.flatten_util.ravel_pytree(Sv_damped)
        return result_flat

    delta_flat, _ = jax.scipy.sparse.linalg.cg(
        qgt_matvec, grad_flat, maxiter=CG_MAXITER, tol=1e-5)
    delta = unravel_fn(delta_flat)

    # 4. Update: theta <- theta - lr * delta
    new_params = jax.tree.map(lambda p, d: p - LR * d, params, delta)

    return data, new_params, loss, aux_data, pmove

# ======================== Checkpoint setup ========================
ckpt_save_path = ckpt_module.create_save_path(CKPT_DIR)

# ======================== Training loop ========================
weighted_stats = None
t0 = time.time()
for t in range(VMC_STEPS):
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    data, params, loss, aux_data, pmove = minsr_step(
        data, params, subkeys, mcmc_width)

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
