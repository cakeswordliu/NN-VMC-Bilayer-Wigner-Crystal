# Bilayer Wigner Crystal — Neural Network VMC

Neural network variational Monte Carlo (NN-VMC) for bilayer Wigner crystals using the Psiformer architecture with MinSR optimizer.

## Project Structure

```
Bilayer_Wigner_Crystal/
├── learnablepbc/     # PBC + coherent state backbone + learnable lattice sites (B=1)
├── disk/             # Disk geometry (open boundary, B=1, coherent state)
├── nocoherent/       # PBC + no coherent state (B=0, r_s=35, free-electron KE)
└── check_convergence.py  # Utility to check training convergence from logs
```

### learnablepbc/
Periodic boundary conditions with magnetic field B=1 (LLL gauge). Uses a coherent state backbone:
```
log_psi_total = log_psi_coherent(r, R) + log_psi_NN(r)
```
Lattice sites R_up, R_down are learnable parameters optimized by MinSR alongside NN weights.

### disk/
Disk geometry (no PBC). Direct Coulomb interaction + disk confining potential. Both coherent-state (learnable sites) and nocoherent (pure NN) configs included. Includes filling fraction studies at different ν values.

### nocoherent/
PBC with NO magnetic field and NO coherent state. Free-electron kinetic energy `-½∇²` with Ewald-summed bilayer Coulomb scaled by r_s=35 (deep crystal regime). Pure Psiformer + Jastrow.

## Installation

```bash
cd <project_directory>  # e.g., cd learnablepbc/
pip install -e .
```

### Dependencies
- JAX + JAXlib (with GPU support recommended)
- [kfac-jax](https://github.com/deepmind/kfac-jax)
- [folx](https://github.com/microsoft/folx)
- NumPy, SciPy, absl-py, chex, optax, ml-collections, h5py

## Running

Each config is a self-contained training script. Run from the project subdirectory:

```bash
cd learnablepbc/
python periodicwave/configs/run_bilayer_N8_Da005_learnable.py 2>&1 | tee results.log
```

```bash
cd disk/
python periodicwave/configs/run_bilayer_N8_disk_Da04_hex_learnable.py 2>&1 | tee results.log
```

```bash
cd nocoherent/
python periodicwave/configs/run_bilayer_N8_pbc_Da04_nocoherent.py 2>&1 | tee results.log
```

## Physics

- **System**: Bilayer 2D electron gas, N=8 (4 per layer)
- **Filling**: ν = 1/5 (default)
- **Wavefunction**: Psiformer (transformer-based antisymmetric NN) + Padé Jastrow
- **Optimizer**: MinSR (Minimum Stochastic Reconfiguration, Chen & Heyl 2023)
- **Coherent state**: LLL orbital `φ(r,R) = exp[-|r-R|²/(4ℓ_B²) + i(xRy-yRx)/(2ℓ_B²)]`
- **Layer separation**: D/a parameter controls inter-layer distance (a = Wigner-Seitz radius)

## Key Parameters

| Parameter | Typical Value | Description |
|-----------|--------------|-------------|
| N_ELEC | 8 | Total electrons (4 up + 4 down) |
| NU | 1/5 | Filling fraction |
| D/a | 0.05 – 1.0 | Layer separation / Wigner-Seitz radius |
| BATCH_SIZE | 4000 | MCMC walkers |
| LR | 3e-3 | Learning rate |
| LR_DELAY | 100000 | LR schedule delay |
| VMC_STEPS | 150000 | Training iterations |
| N_JAC_SAMPLES | 64 | Jacobian subsample size for MinSR |

## License

Apache 2.0
