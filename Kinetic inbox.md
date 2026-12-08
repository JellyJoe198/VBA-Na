import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

files = [
    ("Liu2026_fig11a_0.2C.csv", "0.2C"),
    ("Liu2026_fig11b_0.5C.csv", "0.5C"),
    ("Liu2026_fig11c_1.0C.csv", "1.0C"),
]

chemistries = ["NFM", "NCA", "CFM", "NFPP", "LFP"]
colors = {
    "NFM":  "#484848",
    "NCA":  "#4B91B9",
    "CFM":  "#79C379",
    "NFPP": "#E08850",
    "LFP":  "#BCD4E5",
}

pulse_scales = {}

T_PULSE = 10.0   # Discharge duration (s)
DT_OHM = 0.1     # Short timestep after fixed points for ohmic jump (s)


def rc2_pulse_relax_model(t, r0, r1, tau1, r2, tau2):
    """Normalized 2-RC pulse (0 < t <= 10 s) and relaxation (t > 10 s) model.
    
    Processes in series:
      - r0: instantaneous ohmic resistance drop
      - (r1, tau1): fast double-layer capacitance & charge-transfer resistance
      - (r2, tau2): slow concentration-gradient / solid-state diffusion polarization
    """
    v = np.ones_like(t, dtype=float)
    pulse = (t > 0.0) & (t <= T_PULSE)
    relax = t > T_PULSE

    v[pulse] = (
        1.0
        - r0
        - r1 * (1.0 - np.exp(-t[pulse] / tau1))
        - r2 * (1.0 - np.exp(-t[pulse] / tau2))
    )
    v[relax] = (
        1.0
        - r1 * (1.0 - np.exp(-T_PULSE / tau1)) * np.exp(-(t[relax] - T_PULSE) / tau1)
        - r2 * (1.0 - np.exp(-T_PULSE / tau2)) * np.exp(-(t[relax] - T_PULSE) / tau2)
    )
    return v


def estimate_r0_from_fixed_points(t, v, dt=DT_OHM):
    """Estimate normalized ohmic step r0 = dV_norm at dt after t=0 and t=10 s."""
    # Interpolate at t = dt (after discharge start at (0, 1))
    v_after_start = np.interp(dt, t, v)
    r0_start = 1.0 - v_after_start

    # Interpolate at t = 10 + dt (after discharge stop at (10, 0))
    v_after_stop = np.interp(T_PULSE + dt, t, v)
    r0_stop = v_after_stop - 0.0

    # Average both instantaneous steps (clamped to valid physical bounds)
    r0_est = np.clip(0.5 * (r0_start + r0_stop), 0.0, 0.99)
    return r0_est, r0_start, r0_stop


records = []
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)

for ax, (csv_file, crate) in zip(axes, files):
    df = pd.read_csv(csv_file).sort_values("Time_s").reset_index(drop=True)
    t_all = df["Time_s"].to_numpy(dtype=float)

    ax.axvspan(0, T_PULSE, color="#ECECEC", zorder=0)
    ax.axvline(0, color="#999999", linestyle="--", linewidth=0.9, zorder=1)
    ax.axvline(T_PULSE, color="#999999", linestyle="--", linewidth=0.9, zorder=1)

    for chem in chemistries:
        v_all = df[chem].to_numpy(dtype=float)

        # 1. Ohmic step estimate from fixed points + 0.1 s
        r0_est, r0_start, r0_stop = estimate_r0_from_fixed_points(t_all, v_all, dt=DT_OHM)

        # 2. Fit 2-RC polarization (fast: r1, tau1; slow: r2, tau2) on post-ohmic transient regions:
        #    [DT_OHM, 10 s] during discharge and [10 + DT_OHM, end] during relaxation
        fit_mask = ((t_all >= DT_OHM) & (t_all <= T_PULSE)) | (t_all >= T_PULSE + DT_OHM)
        t_fit = t_all[fit_mask]
        v_fit = v_all[fit_mask]

        # Enforce fixed-point consistency at t=10 s:
        #   r0 + r1*(1 - exp(-10/tau1)) + r2*(1 - exp(-10/tau2)) = 1
        # Parameterize via fast-branch polarization weight w1 in (0, 1):
        #   r1*(1 - exp(-10/tau1)) = w1 * (1 - r0_est)
        #   r2*(1 - exp(-10/tau2)) = (1 - w1) * (1 - r0_est)
        def fixed_r0_2rc_model(t_arr, tau1, tau2, w1):
            r_pol = 1.0 - r0_est
            r1_constrained = (w1 * r_pol) / (1.0 - np.exp(-T_PULSE / tau1))
            r2_constrained = ((1.0 - w1) * r_pol) / (1.0 - np.exp(-T_PULSE / tau2))
            return rc2_pulse_relax_model(t_arr, r0_est, r1_constrained, tau1, r2_constrained, tau2)

        popt, _ = curve_fit(
            fixed_r0_2rc_model,
            t_fit,
            v_fit,
            p0=[0.3, 6.0, 0.5],
            bounds=([0.05, 1.5, 0.01], [1.5, 100.0, 0.99]),
            maxfev=10000,
        )
        tau1_fit, tau2_fit, w1_fit = [float(val) for val in popt]
        r_pol = 1.0 - r0_est
        r1_fit = float((w1_fit * r_pol) / (1.0 - np.exp(-T_PULSE / tau1_fit)))
        r2_fit = float(((1.0 - w1_fit) * r_pol) / (1.0 - np.exp(-T_PULSE / tau2_fit)))
        c1_norm = tau1_fit / r1_fit
        c2_norm = tau2_fit / r2_fit

        # Compute fit RMSE across t > 0
        active_mask = t_all > 0
        v_pred = rc2_pulse_relax_model(t_all[active_mask], r0_est, r1_fit, tau1_fit, r2_fit, tau2_fit)
        rmse = float(np.sqrt(np.mean((v_all[active_mask] - v_pred) ** 2)))

        # Optional conversion to physical units if (dV_10s, I_pulse) is provided
        if (chem, crate) in pulse_scales:
            dv_10s, i_pulse = pulse_scales[(chem, crate)]
            r_10s = dv_10s / abs(i_pulse)
            r0_phys = r0_est * r_10s
            r1_phys = r1_fit * r_10s
            c1_phys = tau1_fit / r1_phys
            r2_phys = r2_fit * r_10s
            c2_phys = tau2_fit / r2_phys
        else:
            r0_phys, r1_phys, c1_phys, r2_phys, c2_phys = np.nan, np.nan, np.nan, np.nan, np.nan

        records.append({
            "Chemistry": chem,
            "C_rate": crate,
            "r0_start_norm": r0_start,
            "r0_stop_norm": r0_stop,
            "r0_norm": r0_est,
            "r1_norm": r1_fit,
            "c1_norm_s": c1_norm,
            "tau1_s": tau1_fit,
            "r2_norm": r2_fit,
            "c2_norm_s": c2_norm,
            "tau2_s": tau2_fit,
            "RMSE_norm": rmse,
            "R0_Ohm": r0_phys,
            "R1_Ohm": r1_phys,
            "C1_F": c1_phys,
            "R2_Ohm": r2_phys,
            "C2_F": c2_phys,
        })

        # Plot raw data (solid) vs. fitted 2-RC curve (dashed)
        ax.plot(t_all, v_all, color=colors[chem], linewidth=2.0, label=f"{chem} data")
        t_dense = np.linspace(0.001, t_all.max(), 400)
        ax.plot(
            t_dense,
            rc2_pulse_relax_model(t_dense, r0_est, r1_fit, tau1_fit, r2_fit, tau2_fit),
            color=colors[chem],
            linestyle="--",
            linewidth=1.3,
            alpha=0.9,
        )

    ax.set_title(f"{crate} (solid: data, dashed: 2-RC fit)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)", fontsize=11)
    ax.set_xlim(-1, 15)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, linestyle=":", alpha=0.5)

axes[0].set_ylabel("Normalized Voltage ($V_{norm}$)", fontsize=11)
axes[2].legend(loc="upper center", bbox_to_anchor=(0.45, 0.96), frameon=True, facecolor="white", framealpha=0.95)
plt.tight_layout()
plt.savefig("Liu2026_fig11_recreated_2rc_fits.png", dpi=300, bbox_inches="tight")
plt.close()

results_df = pd.DataFrame(records)
disp_cols = [c for c in results_df.columns if not results_df[c].isna().all()]
print("=== Per-C-Rate Fitted 2-RC Equivalent Circuit Parameters ===")
print(results_df[disp_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

avg_df = (
    results_df.groupby("Chemistry", sort=False)
    .agg(
        r0_norm_mean=("r0_norm", "mean"),
        r0_norm_std=("r0_norm", "std"),
        r1_norm_mean=("r1_norm", "mean"),
        r1_norm_std=("r1_norm", "std"),
        c1_norm_s_mean=("c1_norm_s", "mean"),
        tau1_s_mean=("tau1_s", "mean"),
        tau1_s_std=("tau1_s", "std"),
        r2_norm_mean=("r2_norm", "mean"),
        r2_norm_std=("r2_norm", "std"),
        c2_norm_s_mean=("c2_norm_s", "mean"),
        tau2_s_mean=("tau2_s", "mean"),
        tau2_s_std=("tau2_s", "std"),
        RMSE_norm_mean=("RMSE_norm", "mean"),
    )
    .reset_index()
)
print("\n=== C-Rate Averaged 2-RC Equivalent Circuit Parameters (0.2C, 0.5C, 1.0C) ===")
print(avg_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))