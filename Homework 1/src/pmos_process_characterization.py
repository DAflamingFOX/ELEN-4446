import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter
from latex_helper import export_variables_to_latex

show_plot = False
save_plot = True
plot_dir = "src/assets/graphs/"
debug = True

precision = 3
l_p = 2e-6
w_p = 10e-6

kprime_file = "src/ltspice/pmos_kprime_data.txt"
lambda_file = "src/ltspice/pmos_lambda_data.txt"


def parse_kprime_file(filename):
    steps = []
    current_data = []
    step_label = ""

    with open(filename, "r") as f:
        lines = f.readlines()

    # The first line is the header (Ibias, V(vsg))
    headers = lines[0].strip().split()

    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue  # Skip empty lines

        # Check if this line marks a new Step
        if line.startswith("Step Information:"):
            # If we have collected data from a previous step, save it
            if current_data:
                steps.append(
                    {"label": step_label, "data": np.array(current_data, dtype=float)}
                )
                current_data = []  # Reset for next batch

            # Extract the step value (e.g., "Vbs=0") for the label
            step_label = line.split("Step Information: ")[1].split("  (Step")[0]
            step_label = step_label[4:]  # Trim off "Vbs="

        else:
            # This is a data line.
            # The file is tab-separated: Col 0 is Ibias, Col 1 is V(vsg)
            parts = line.split()
            try:
                # Append [Ibias, V(vsg)]
                current_data.append([float(parts[0]), float(parts[1])])
            except ValueError:
                continue

    # Don't forget to append the very last step after the loop finishes
    if current_data:
        steps.append({"label": step_label, "data": np.array(current_data, dtype=float)})

    return steps


# Id = k_p'*(w/l)*(V_sg - V_T)^2
# sqrt(Id) = sqrt(k_p' * w / l) * (V_sg - V_T)
# sqrt(Id) = sqrt(k_p' * w / l) * V_sg - sqrt(k_p' * w / l) * V_T
# sqrt(l / (k_p' * w)) * sqrt(Id) = V_sg - V_T
# V_sg = sqrt(l / (k_p' * w)) * sqrt(Id) + V_T
def extract_vth_and_slopes(data_blocks):

    vth_list = []
    slope_list = []
    vbs_list = []
    two_norm_list = []

    if debug:
        print("--- Analyzing LTSpice Data ---")

    for block in data_blocks:
        # Parse Vbs from label
        label = block["label"]
        if "m" in label:
            vbs = float(label.replace("m", "")) / 1000.0
        else:
            vbs = float(label)

        # Data
        i_d = block["data"][:, 0]
        v_sg = block["data"][:, 1]

        # Regression: V_sg = m * sqrt(I_d) + V_T
        p, r, _, _, _ = np.polyfit(np.sqrt(i_d), v_sg, deg=1, full=True)

        m = p[0]
        b = p[1]
        two_norm = np.sqrt(r[0])

        vth = b

        vth_list.append(vth)
        slope_list.append(m)
        vbs_list.append(vbs)
        two_norm_list.append(two_norm)

        if debug:
            print(
                f"V_bs = {vbs:<10.3f} m = {m:<12.5f} V_th = {vth:<12.5f} 2-norm = {two_norm:<12.5f}"
            )

    if debug:
        print()
    return (
        np.array(vth_list),
        np.array(slope_list),
        np.array(vbs_list),
        np.array(two_norm_list),
    )


def parse_lambda_file(filename):
    steps = []
    current_data = []
    step_label = ""

    with open(filename, "r", encoding="latin-1") as f:
        lines = f.readlines()

    # The first line is the header (Vsupply, I(Vds))
    headers = lines[0].strip().split()

    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue  # Skip empty lines

        # Check if this line marks a new step
        if line.startswith("Step Information:"):
            # If we have collected data from a previous step, save it
            if current_data:
                steps.append(
                    {"label": step_label, "data": np.array(current_data, dtype=float)}
                )
                current_data = []  # Reset for next batch

            # Extract the step value (e.g., "Lp=300n") for the label
            step_label = line.split("Step Information: ")[1].split("  (Step")[0]
            step_label = step_label[3:]  # Trim off the "Lp="

        else:
            # This is a data line.
            # The file is tab-separated: Col 0 is Vsupply, Col 1 is I(Vds)
            parts = line.split()
            try:
                # Append [Vdd, I(Vds)]
                current_data.append([float(parts[0]), float(parts[1])])
            except ValueError:
                continue

    # Don't forget to append the very last step after the loop finishes
    if current_data:
        steps.append({"label": step_label, "data": np.array(current_data, dtype=float)})

    return steps


# --- Main ---

# Make the plot dir if saving plots
if save_plot:
    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir)

# Load the data
if debug:
    print(f"Parsing file: {kprime_file} ...")
    print()
data_blocks = parse_kprime_file(kprime_file)

# Extract Vth and slopes for all steps
vth_vals, m_vals, vbs_vals, twonorm_vals = extract_vth_and_slopes(data_blocks)

# Create sqrt(Id) vs V_gs plot.
colors = ["b", "g", "r", "c"]
plt.figure(figsize=(10, 7))
for i, block in enumerate(data_blocks):
    sqrt_id = np.sqrt(block["data"][:, 0])
    vsg = block["data"][:, 1]

    b = vth_vals[i]
    x = np.linspace(b - 0.01, vsg[-1], 100)
    y = (1 / m_vals[i]) * x - ((1 / m_vals[i]) * b)
    plt.plot(x, y, color=colors[i])

    plt.plot(
        vsg,
        sqrt_id,
        "s",
        markersize=3,
        color=colors[i],
        label=rf"$V_{{bs}}$={block['label']}V",
    )

plt.plot(np.linspace(1, 2.1, 100), np.zeros(100), "m--")
plt.plot(vth_vals, np.zeros(4), "k*", label=r"$\|V_{T}\|$")
plt.grid(True, axis="both", which="both", alpha=0.5)
plt.xlabel(r"$V_{sg}$  (V)")
plt.ylabel(r"$\sqrt{I_{d}}$  $(A^{\frac{1}{2}})$")
plt.title(r"$\sqrt{I_{d}}$ vs $V_{sg}$")
plt.legend(loc="upper left")
if save_plot:
    plt.savefig(f"{plot_dir}pmos_drain-current_vs_source-gate-voltage.png", dpi=300)
if show_plot:
    plt.show()

#
# --- Calculate k_p' ---
# k_p' = (2 * l) / (w / m^2)
#
m_0 = m_vals[0]
kpp = (2 * l_p) / (w_p * (m_0**2))
kpp_twonorm = twonorm_vals[0]

if debug:
    print("--- k_p' calculation ---")
    print(f"m_0\t= {m_0:<.12f}")
    print(f"l_p\t= {l_p:<.12f}")
    print(f"w_p\t= {w_p:<.12f}")
    print(f"k_p'\t= {kpp:<.12f}")
    print(f"2-norm\t= {kpp_twonorm:<.12f}")
    print()

#
# --- V_T0p calculation ---
# V_T0 = -b (if V_sb == 0)
#
b_0 = vth_vals[0]
vt0 = -b_0

if debug:
    print("--- V_T0 calculation ---")
    print(f"b_0\t= {b_0:<.12f}")
    print(f"V_T0\t= {vt0:<.12f}")
    print()

#
# --- 2phi_f calculation ---
#
a1 = vth_vals[1] - vth_vals[0]
a2 = vth_vals[2] - vth_vals[0]
a3 = vth_vals[3] - vth_vals[0]
gamma_term = lambda tpf, vsb: np.sqrt(tpf + vsb) - np.sqrt(tpf)
e1 = lambda tpf: (gamma_term(tpf, vbs_vals[2]) / gamma_term(tpf, vbs_vals[1])) - (
    a2 / a1
)
e2 = lambda tpf: (gamma_term(tpf, vbs_vals[3]) / gamma_term(tpf, vbs_vals[2])) - (
    a3 / a2
)
twonorm = lambda e1, e2: (e1**2 + e2**2) ** 0.5

best_iter = 0
tpf_vals = np.linspace(0.3, 1.3, 10_000)
residual_vals = np.ones(10_000, dtype=float)

for i, tpf in enumerate(tpf_vals):
    residual_vals[i] = twonorm(e1(tpf), e2(tpf))
    if residual_vals[i] < residual_vals[best_iter]:
        best_iter = i

if debug:
    print("--- 2phif calculation---")
    print(f"a1\t= {a1:<.12f}")
    print(f"a2\t= {a2:<.12f}")
    print(f"a3\t= {a3:<.12f}")
    print(f"2phi_F\t= {tpf_vals[best_iter]:<.12f}")
    print(f"error\t= {residual_vals[best_iter]:<.12f}")
    print()

    plt.figure(figsize=(10, 7))
    plt.grid(True, "both")
    plt.semilogy(tpf_vals, residual_vals, ".", color="b", markersize=1, label="Data")
    plt.plot(
        tpf_vals[best_iter],
        residual_vals[best_iter],
        "*",
        color="m",
        markersize=10,
        label="Best",
    )
    plt.title(r"2-norm error vs $2\phi_{F}$ estimates")
    plt.xlabel(r"$2\phi_{F}$")
    plt.ylabel("2-norm error")
    plt.legend(loc="upper left")
    if save_plot:
        plt.savefig(f"{plot_dir}pmos_2-norm-error_vs_two-phi-f.png", dpi=300)
    if show_plot:
        plt.show()

#
# --- gamma calculation ---
#

# This creates an array of V_{Tn} - V_{T0} values for each V_bs value.
y_vals = list(map(lambda vtn: vtn - vt0, vth_vals))
# This creates an array of sqrt(2phi_F + V_bs) - sqrt(2phi_F) values for each V_bs.
x_vals = list(
    map(
        lambda vbs: np.sqrt(tpf_vals[best_iter] + vbs) - np.sqrt(tpf_vals[best_iter]),
        vbs_vals,
    )
)

p, r, _, _, _ = np.polyfit(x_vals, y_vals, deg=1, full=True)
m = p[0]
b = p[1]

gamma = m
gamma_twonorm = np.sqrt(r[0])

# Line variables for the fit.
x = np.linspace(x_vals[0], x_vals[-1], 100)
y = m * x + b

if debug:
    print("--- gamma calculation ---")
    print(f"gamma\t= {gamma:<.12f}")
    print()

    plt.figure(figsize=(10, 7))
    plt.grid(axis="both")
    plt.plot(x_vals, y_vals, "s", color="b", label="Data")
    plt.plot(x, y, color="b", label="Fit")
    plt.legend(loc="upper left")
    plt.xlabel(r"$\sqrt{2\phi_{F} + V_{bs}} - \sqrt{2\phi_{F}}$  $(\sqrt{V})$")
    plt.ylabel(r"$V_{T}$  (V)")
    plt.title(r"Threshold Voltage vs Body-Source Voltage")
    if save_plot:
        plt.savefig(
            f"{plot_dir}pmos_threshold-voltage_vs_body-source-voltage.png", dpi=300
        )
    if show_plot:
        plt.show()

#
# --- lambda calculation ---
#

# Load the data
if debug:
    print(f"Parsing file: {lambda_file} ...")
    print()
data_blocks = parse_lambda_file(lambda_file)

plt.figure(figsize=(10, 7))
colors = ["b", "g", "r", "c", "m"]
for i, block in enumerate(data_blocks):
    plt.plot(
        block["data"][:, 0],
        block["data"][:, 1],
        ".",
        markersize=2,
        color=colors[i],
        label=rf"$L_{{p}}$={block['label']}m",
    )
plt.grid(True, axis="both", which="both", alpha=0.5)
plt.xlabel(r"$V_{sd}$  (V)")
plt.ylabel(r"$I_{d}$  (A)")
plt.title(r"$I_{d}$ vs $V_{sd}$ for Varying Channel Lengths")
plt.legend(loc="upper left")
if save_plot:
    plt.savefig(f"{plot_dir}pmos_drain-current_vs_source-drain-voltage.png", dpi=300)
if show_plot:
    plt.show(block=False)

lambda_vals = []
lambda_twonorm_vals = []
l_vals = [300e-9, 500e-9, 1e-6, 1.5e-6, 2e-6]

if debug:
    print("--- lambda calculation ---")

for i, block in enumerate(data_blocks):
    vsd = block["data"][:, 0]
    current = block["data"][:, 1]

    # Find the most accurate fit.
    v_range = 200e-3
    v_start = 0.7  # Start well into saturated, but avoiding any potential punch-through
    v_end = v_start + v_range

    mask = (vsd >= v_start) & (vsd <= v_end)
    p, r, _, _, _ = np.polyfit(vsd[mask], current[mask], deg=1, full=True)
    m = p[0]
    b = p[1]
    lam = m / b
    lambda_vals.append(lam)
    lambda_twonorm_vals.append(np.sqrt(r[0]))

    if debug:
        print(f"L_p\t= {l_vals[i]:<.12f}\tLambda:\t= {lam:<.12f}")

    # Add the line segment to the plot.
    if debug:
        x = np.linspace(v_start, v_end, 100)
        plt.plot(x, m * x + b, "y", linewidth=3)

if debug:
    print()
    plt.title(r"$I_{d}$ vs $V_{sd}$ for Varying Channel Lengths with Estimation Widows")
    if save_plot:
        plt.savefig(
            f"{plot_dir}pmos_drain-current_vs_source-drain-voltage_with_windows.png",
            dpi=300,
        )
    if show_plot:
        plt.show()

plt.figure(figsize=(10, 7))
plt.plot(l_vals, lambda_vals, "sb", markersize=5, label="Data")
plt.plot(l_vals, lambda_vals, "b")
plt.xlabel("Channel Length (m)")
plt.ylabel(r"$\lambda_{p}$  (V$^{-1}$)")
plt.title(r"$\lambda_{p}$ vs Channel Length")
plt.grid(axis="both", which="both", alpha=0.5)
plt.legend(loc="upper left")
if save_plot:
    plt.savefig(f"{plot_dir}pmos_lambda_vs_channel-length.png", dpi=300)
if show_plot:
    plt.show()

#
# --- Results ---
#
kpp_fmt = EngFormatter(unit="A/V^2", places=precision)
vt0_fmt = EngFormatter(unit="V", places=precision)
tpf_fmt = EngFormatter(unit="V", places=precision)
gamma_fmt = EngFormatter(
    unit="V^1/2",
    places=precision,
)
lambda_fmt = EngFormatter(unit="V^-1", places=precision)
print("--- PMOS Process Characterization Results ---")
print(f"k_p'\t\t= {kpp_fmt(kpp)}")
print(f"V_T0\t\t= {vt0_fmt(vt0)}")
print(f"2phi_F\t\t= {tpf_fmt(tpf_vals[best_iter])}")
print(f"gamma\t\t= {gamma_fmt(gamma)}")
for i, lam in enumerate(lambda_vals):
    print(f"lambda_{i+1}\t= {lambda_fmt(lam)}")

vars_to_export = {
    "kpp": {"val": kpp, "unit": "A/V{^2}"},
    "vtopmos": {"val": vt0, "unit": "V"},
    "kpptwonorm": {"val": kpp_twonorm, "unit": "", "fmt": "sci"},
    "tpfp": {"val": tpf_vals[best_iter], "unit": "V"},
    "tpfptwonorm": {"val": residual_vals[best_iter], "unit": "", "fmt": "sci"},
    "gammap": {"val": gamma, "unit": "V^{1/2}"},
    "gammaptwonorm": {"val": gamma_twonorm, "unit": "", "fmt": "sci"},
    "lambdapone": {"val": lambda_vals[0], "unit": "V^{-1}"},
    "lambdaptwo": {"val": lambda_vals[1], "unit": "V^{-1}"},
    "lambdapthree": {"val": lambda_vals[2], "unit": "V^{-1}"},
    "lambdapfour": {"val": lambda_vals[3], "unit": "V^{-1}"},
    "lambdapfive": {"val": lambda_vals[4], "unit": "V^{-1}"},
    "lambdaptwonormone": {"val": lambda_twonorm_vals[0], "unit": "", "fmt": "sci"},
    "lambdaptwonormtwo": {"val": lambda_twonorm_vals[1], "unit": "", "fmt": "sci"},
    "lambdaptwonormthree": {"val": lambda_twonorm_vals[2], "unit": "", "fmt": "sci"},
    "lambdaptwonormfour": {"val": lambda_twonorm_vals[3], "unit": "", "fmt": "sci"},
    "lambdaptwonormfive": {"val": lambda_twonorm_vals[4], "unit": "", "fmt": "sci"},
}

export_variables_to_latex(vars_to_export, filename="src/assets/pmos_parameters.tex")
