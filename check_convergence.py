#!/usr/bin/env python3
"""
Convergence checker for VMC training logs.
Parses the log file, plots energy vs step, and detects when energy plateaued.

Usage:
    python check_convergence.py results_bilayer_N8_Da053_learnable.log
    python check_convergence.py *.log          # check all logs
"""

import sys
import os
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def parse_log(logfile):
    """Extract step, energy, ewvar from a VMC log file."""
    steps, energies, ewvars = [], [], []
    with open(logfile) as f:
        for line in f:
            if '| E ' in line and 'vmc' in line:
                parts = line.split('|')
                try:
                    s = int(parts[0].split()[1])
                    e = float(parts[1].split()[1])
                    v = float(parts[2].split()[1])
                    if not (np.isnan(e) or np.isnan(v)):
                        steps.append(s)
                        energies.append(e)
                        ewvars.append(v)
                except:
                    pass
    return np.array(steps), np.array(energies), np.array(ewvars)


def detect_plateau(energies, window=500, threshold=0.05):
    """Detect when energy plateaued.

    Computes running mean in windows of `window` steps.
    Plateau = when the change between consecutive windows < threshold.

    Returns:
        plateau_idx: index where plateau starts (in the smoothed array)
        smoothed: running-mean energy array
    """
    if len(energies) < 2 * window:
        return len(energies) - 1, energies

    # Running mean
    kernel = np.ones(window) / window
    smoothed = np.convolve(energies, kernel, mode='valid')

    # Find where consecutive window means differ by < threshold
    diffs = np.abs(np.diff(smoothed))

    # Use a rolling max of diffs to be robust
    roll_window = min(200, len(diffs) // 4)
    if roll_window < 10:
        return len(energies) - 1, smoothed

    rolling_max_diff = np.array([
        np.max(diffs[max(0, i - roll_window):i + 1])
        for i in range(len(diffs))
    ])

    # Plateau = rolling max diff < threshold
    plateau_mask = rolling_max_diff < threshold
    if np.any(plateau_mask):
        plateau_start = np.argmax(plateau_mask)
        return plateau_start + window // 2, smoothed
    else:
        return len(energies) - 1, smoothed


def check_one_log(logfile):
    """Analyze one log file and produce a convergence plot."""
    basename = os.path.basename(logfile).replace('.log', '')
    steps, energies, ewvars = parse_log(logfile)

    if len(steps) == 0:
        print(f"  {basename}: no VMC data found")
        return

    # Detect plateau
    plateau_idx, smoothed = detect_plateau(energies)
    plateau_step = steps[min(plateau_idx, len(steps) - 1)]

    # Stats
    last_100 = energies[-min(100, len(energies)):]
    E_mean = np.mean(last_100)
    E_std = np.std(last_100)
    last_ewvar = ewvars[-1] if len(ewvars) > 0 else float('nan')

    print(f"  {basename}:")
    print(f"    Steps: {int(steps[0])} → {int(steps[-1])} ({len(steps)} points)")
    print(f"    E (last 100): {E_mean:.4f} ± {E_std:.4f}")
    print(f"    ewvar (final): {last_ewvar:.6f}")
    print(f"    Plateau ~step: {int(plateau_step)}")

    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    # Energy
    ax1.plot(steps, energies, lw=0.4, alpha=0.4, color='steelblue', label='E (raw)')
    if len(smoothed) > 1:
        offset = (len(energies) - len(smoothed)) // 2
        smooth_steps = steps[offset:offset + len(smoothed)]
        ax1.plot(smooth_steps, smoothed, lw=1.5, color='navy', label='E (smoothed)')
    ax1.axvline(plateau_step, color='red', ls='--', lw=1, alpha=0.7,
                label=f'Plateau ~{int(plateau_step)}')
    ax1.axhline(E_mean, color='green', ls=':', lw=1, alpha=0.7,
                label=f'E_final={E_mean:.3f}')
    ax1.set_ylabel('Energy')
    ax1.set_title(f'{basename}  |  E={E_mean:.3f} ± {E_std:.3f}  |  plateau ~step {int(plateau_step)}')
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    # EW Variance
    ax2.semilogy(steps, np.clip(ewvars, 1e-6, None), lw=0.6, color='darkorange', label='ewvar')
    ax2.axvline(plateau_step, color='red', ls='--', lw=1, alpha=0.7)
    ax2.set_ylabel('EW Variance')
    ax2.set_xlabel('VMC Step')
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    outfile = f'convergence_{basename}.png'
    fig.savefig(outfile, dpi=150)
    print(f"    Plot: {outfile}")
    plt.close(fig)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python check_convergence.py <logfile> [logfile2 ...]")
        sys.exit(1)

    import glob
    logfiles = []
    for arg in sys.argv[1:]:
        logfiles.extend(glob.glob(arg))

    logfiles = sorted(set(logfiles))
    print(f"Checking {len(logfiles)} log file(s):\n")

    for lf in logfiles:
        check_one_log(lf)
        print()
