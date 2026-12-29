# MgAlloy-PIML Studio v1.0

**Conformal Physics-Informed Machine Learning Workstation for Wrought Magnesium Alloys**

**MgAlloy-PIML Studio** is a zero-code web and standalone Windows desktop workstation for mechanical property prediction, metallurgical guardrail auditing, mechanistic interpretation, and risk-aware inverse design of wrought magnesium alloys. Built on 667 multi-stage heat-treated and extruded wrought Mg records (from a 2,351-record curated corpus), it integrates a 25-member XGBoost ensemble, a 15-member extrapolative Ridge-residual Hybrid surrogate, group-aware split conformal calibration (ECE = 0.016), exact TreeSHAP attribution, and optional local **TC-Python (TCMG8)** verification.

---

## Access & Download

- **Online Web Workstation (No Installation Required):** [**Launch MgAlloy-PIML Studio**](https://mgalloy-piml-studio-yv39jtcpsvcanfegilhypx.streamlit.app/)
- **Windows Desktop Installer (`.exe`):** Download the latest installer from [**Releases**](https://github.com/Runp-M/MgAlloy-PIML-Studio-Release/releases/latest)
- **License:** [Restricted Academic Research License](./LICENSE)

> **Repository Scope:** This public release repository hosts the standalone Windows installer, documentation, screenshots, and license only. Source code and frozen model bundles are available upon reasonable academic request (see **Code Availability** below).

---

## What You Can Do with MgAlloy-PIML Studio

- **Predict mechanical properties with calibrated safety floors:** Evaluate UTS, YS, work-hardening capacity ($\Delta\sigma_{\text{WH}}$), elongation to fracture (EL), and specific UTS ($\text{kN}\cdot\text{m/kg}$) alongside 80%/90% marginal and 90% simultaneous group-joint (`GJ90`) conformal lower bounds.
- **Audit reliability before running experiments:** Automatically inspect 41-D physical applicability-domain (5-NN) distance, model disagreement ($\vert{}\text{Hybrid} - \text{XGB}\vert{}$), matched-process baseline gains over Mg–9Gd–3Y–1Zn–0.5Zr, and the three closest experimental literature records.
- **Guard against incipient melting & microstructural failure:** Check the symbolic strength–ductility synergy band ($\Phi_{\text{HT}} \in [0.656, 0.899]$), heat-treatment margins against equilibrium and Scheil solidus limits, adiabatic extrusion heating, Zener–Hollomon DRX regime, $\text{RE/Zn}_{\text{at}}$ phase selection, and Al–Zr melt-poisoning risk.
- **Screen 5,000 safe inverse-design routes:** Filter applicability-domain-safe Mg–Gd–Y–Zn–Zr T5/T4 candidates by custom UTS, EL, and Gd limits under risk-aware lower-confidence criteria, and export paired candidate-and-reference `TC_Requests.csv` files for direct CALPHAD verification.
- **Diagnose mechanisms and optimize schedules:** Obtain exact 25×XGBoost TreeSHAP attributions, one-sentence metallurgical root-cause synthesis, 1-D What-If sensitivity sweeps, and solidus-constrained T5/T4 process optimization for any custom alloy composition.

---

## 3-Minute Quick-Start Walkthrough 

To quickly verify the software workflows demonstrated in the manuscript (Figs. 8–9), open the [**Web Workstation**](https://mgalloy-piml-studio-yv39jtcpsvcanfegilhypx.streamlit.app/) or Windows app and follow these five steps:

1. **Load a built-in preset:** In the left sidebar, select **`Candidate #3 — T4 Balanced`** (or **`Candidate #1 — T5 High Strength`**) to see real-time updates across the **Overview** strength–ductility map and Modules 01, 02, and 04.
2. **Audit calibrated bounds & precedents (`01 · Forward Prediction`):** Review the XGBoost and Hybrid predictions, 90% conformal lower bounds, and matched-process benchmark bar chart. Expand **Conformal Bounds, Nearest Exp. Analogues & Audit Export** to inspect `GJ90` simultaneous bounds, the closest experimental records in 41-D physics space, and download `MgAlloy_Recipe_Audit.csv`.
3. **Check synergy & thermal margins (`02 · Synergy & Melting`):** Inspect the $\Phi_{\text{HT}}$ synergy gauge, heat-treatment/extrusion temperature safety bars, and the three-card physical metallurgy strip (phase selection, freezing range/castability, and adiabatic DRX audit).
4. **Run constrained inverse design (`03 · Inverse Design`):** Adjust the **Minimum UTS**, **Minimum Elongation**, and **Maximum Gd** sliders, switch between **UTS** and **Specific UTS**, export **`TC_Requests.csv`**, or click **`Load Selected into Sidebar`** to inspect any Pareto candidate in detail.
5. **Explore mechanisms & optimize a schedule (`04 · Mechanism (SHAP)`):** Inspect the TreeSHAP bar chart and automated metallurgical root-cause summary, sweep any composition or process parameter in the **What-If Sensitivity** plot, and expand **Physics-Constrained Process Route Optimizer** to generate thermally safe T5/T4 schedules for your current composition.

---

## Supported Input Space & Presets

| Category | Supported Variables / Built-in Options |
| :--- | :--- |
| **Primary Elements (6)** | `Gd`, `Y`, `Zn`, `Zr`, `Nd`, `Al` (wt.%, `Mg` auto-balanced to 100%) |
| **Minor Elements (5)** | `Mn`, `Ce`, `Dy`, `Er`, `Cu` (wt.%, expandable panel with automatic extrapolation notices) |
| **Thermomechanical Processing (8)** | Homogenization $T$ & $t$, Solution treatment $T$ & $t$, Hot-extrusion $T$ & extrusion ratio (ER), Artificial ageing $T$ & $t$ |
| **Built-in Presets (4)** | `Candidate #1 — T5 High Strength`, `Candidate #3 — T4 Balanced`, `Baseline — Mg-9Gd-3Y-1Zn-0.5Zr (T5)`, `Non-RE Benchmark — ZK60` |

---

## Detailed Module Guide

### Overview
- Displays a live **Active Recipe** summary strip (UTS, EL, $\Phi_{\text{HT}}$, and thermal-safety status) alongside an interactive strength–ductility scatter map locating the current sidebar recipe against the 667-record A1 wrought Mg corpus (distinguishing Mg–Gd–Y–Zn from other wrought Mg families).

### 01 · Forward Prediction
- **Property & Lightweighting KPIs:** Reports XGBoost mean, Ridge-residual Hybrid extrapolation, 90% conformal floor, YS with work-hardening capacity ($\Delta\sigma_{\text{WH}}$) and YS/UTS ratio, EL, rule-of-mixtures density ($\rho$), specific UTS, and relative raw-material cost index.
- **Applicability Domain & Analogues:** Computes 5-NN Euclidean distance in standardized 41-D physics space against A1 Q85/Q95 thresholds (green/amber/red status), flags $\vert{}{\text{Hybrid}} - {\text{XGB}}\vert{}$ divergence and Al–Zr melt poisoning, lists the nearest experimental literature precedents, and compares the recipe against Mg–9Gd–3Y–1Zn–0.5Zr under the identical processing schedule.

### 02 · Synergy & Melting
- **Synergy Descriptor ($\Phi_{\text{HT}}$):** Gauge indicator calibrated to the nested out-of-fold optimal band `[0.656, 0.899]` (peak `0.771`), paired with aging kinetics staging and the closed-form 5-term symbolic expression.
- **Thermal & Metallurgical Guardrails:** Compares peak heat-treatment temperature and adiabatic effective extrusion temperature ($T_{\text{extr}} + \Delta T_{\text{adiab}}$) against Scheil solidus, equilibrium solidus, and liquidus, followed by diagnostic cards for $\text{RE/Zn}_{\text{at}}$ phase selection (14H-LPSO vs. W/I-phase), solidification freezing range ($\Delta T_{\text{frz}}$), and Zener–Hollomon DRX regime.
- **Live Thermo-Calc (TCMG8) Direct Audit Card (Desktop Only, Optional):** When enabled with a locally licensed Thermo-Calc installation, displays direct equilibrium liquidus/solidus, Scheil solidus, $\alpha$-Mg/liquid mole fractions at HT, dissolved Gd/Y/Zn in $\alpha$-Mg (wt.%), and dominant aging precipitate phases (mol.%).

### 03 · Inverse Design
- Independent reverse screener across 5,000 applicability-domain-safe Mg–Gd–Y–Zn–Zr routes (does not depend on sidebar inputs).
- Supports filtering by **Minimum UTS**, **Minimum EL**, **Maximum Gd**, **Process Route** (All / T5-Aged / T4-Extruded), and **Risk Criterion** (Calibrated LCB $\kappa = 0.35$, Mean, 80% or 90% conformal floor), with WebGL Pareto visualization, Top-5 comparison table, **`TC_Requests.csv`** export, and one-click sidebar loading.

### 04 · Mechanism (SHAP)
- **TreeSHAP & Root-Cause Inference:** Exact additive feature attributions averaged across all 25 XGBoost models for both UTS and EL, automatically synthesized into a concise physical-metallurgy explanation highlighting top positive and negative drivers.
- **What-If Sensitivity Sweep:** Ceteris-paribus 1-D sweeps across composition or processing parameters, plotting mean UTS, 90% conformal floor, mean EL, current operating point, and the Scheil solidus redline.
- **Fixed-Chemistry Process Optimizer:** Searches thermally safe T5 and T4 schedules ($T_{\text{HT}} \le T_{\text{sol,eq}} - 12\ ^\circ\text{C}$; $T_{\text{extr,eff}} \le T_{\text{sol,Scheil}} - 20\ ^\circ\text{C}$) for any custom sidebar composition under three selectable objectives (`Balanced Synergy`, `Max Safe Strength`, `High Ductility`) and applies the selected route to the sidebar in one click.

---

## Operating Modes & Thermodynamic Verification

| Feature | Offline ML Screening Mode (Web & Desktop Default) | Live TC-Python Mode (Desktop Optional) |
| :--- | :--- | :--- |
| **Requirement** | None (browser or Windows `.exe` only) | Locally licensed **Thermo-Calc 2025b** + **TCMG8** database |
| **Header Badge** | `Web · Feature Imputation` / `Desktop · Feature Imputation` | `Desktop · Live Thermo-Calc (TCMG8)` |
| **Missing Descriptor Handling** | Internal literature-feature imputation (IDW-KNN over A1) solely to supply inputs for preliminary ML screening | Direct equilibrium and Scheil solidification calculations via `TC-Python` |
| **Quantitative Solidus Verification** | Export `TC_Requests.csv` for external verification in licensed CALPHAD software or DSC | Computed directly and displayed in the **Direct Thermodynamic Audit** card in Module 02 |

> **Engineering & Licensing Notice:** Internal literature-feature imputation is provided strictly to supply missing descriptor inputs to the frozen mechanical-property surrogates during offline screening and **does not substitute for licensed CALPHAD calculations**. Always verify candidate solidus margins near melting boundaries using licensed Thermo-Calc calculations or differential scanning calorimetry (DSC).

---

## Exportable Audit Artifacts

- **`MgAlloy_Recipe_Audit.csv` (Module 01):** Complete tabular record of the active alloy composition, processing schedule, XGBoost/Hybrid predictions, marginal and joint conformal bounds, applicability-domain distance, $\Phi_{\text{HT}}$, and thermal margins.
- **`TC_Requests.csv` (Module 03):** Ready-to-run paired candidate and matched-schedule reference table (`Mg–9Gd–3Y–1Zn–0.5Zr`) formatted for batch verification in Thermo-Calc (`TCMG8`).

---

## System Requirements & Installation (Windows Desktop)

- **Operating System:** Windows 10 or Windows 11 (64-bit)
- **Runtime:** Self-contained desktop installer; no local Python environment is required.
- **Optional Live CALPHAD Mode:** Requires a locally licensed installation of **Thermo-Calc 2025b** with the **TCMG8** database to activate the **Live TC-Python (TCMG8)** toggle.

### Installation Steps

1. Open the [**Releases**](https://github.com/Runp-M/MgAlloy-PIML-Studio-Release/releases/latest) page and download the `.exe` installer under **Assets**.
2. Run the installer and follow the setup wizard.
3. Launch **MgAlloy-PIML Studio** from the desktop shortcut or Start Menu.

---

## Screenshots

<p align="center">
  <img src="./assets/MgAlloy-Showcase.png" width="100%" alt="MgAlloy-PIML Studio — Physics-Informed Design of Wrought Magnesium Alloys">
</p>

<p align="center">
  <a href="https://mgalloy-piml-studio-yv39jtcpsvcanfegilhypx.streamlit.app/">
    <strong>Open the Interactive Web Workstation</strong>
  </a>
</p>

<details>
<summary><strong>View all six screenshots</strong></summary>

<br>

<h3>01 · Studio Overview</h3>
<p>Interactive alloy composition and processing inputs with real-time visualization of the selected alloy in strength–ductility space.</p>
<img src="./assets/mg-overview.jpg" width="100%" alt="Studio Overview">

<br><br>

<h3>02 · Forward Property Prediction</h3>
<p>Prediction of ultimate tensile strength, yield strength, elongation, and specific strength with uncertainty quantification and applicability-domain assessment.</p>
<img src="./assets/mg-properties.jpg" width="100%" alt="Forward Property Prediction">

<br><br>

<h3>03 · Synergy &amp; Thermal Safety Assessment</h3>
<p>Evaluation of the strength–ductility synergy descriptor and thermal safety margins against estimated solidus temperatures.</p>
<img src="./assets/mg-synergy.jpg" width="100%" alt="Synergy and Thermal Safety Assessment">

<br><br>

<h3>04 · Constrained Inverse Design</h3>
<p>Multi-objective screening of alloy candidates under mechanical property, composition, and uncertainty constraints, with interactive Pareto-front visualization.</p>
<img src="./assets/mg-design.jpg" width="100%" alt="Constrained Inverse Design and Pareto Front">

<br><br>

<h3>05 · Mechanism Interpretation (SHAP)</h3>
<p>TreeSHAP-based decomposition of individual predictions to quantify the contributions of composition, processing parameters, and physics-informed descriptors.</p>
<img src="./assets/mg-shap.jpg" width="100%" alt="SHAP-Based Feature Attribution">

<br><br>

<h3>06 · What-If Sensitivity Analysis</h3>
<p>Interactive parameter sweeps to investigate the sensitivity of predicted strength and ductility to variations in alloy composition and processing conditions.</p>
<img src="./assets/mg-sensitivity.jpg" width="100%" alt="What-If Sensitivity Analysis">

</details>

---

## Code Availability & License

- **License:** Copyright © 2026 Runpeng Miao. All rights reserved. Distributed under the [Restricted Academic Research License](./LICENSE). This software is provided strictly for non-commercial academic research and peer review; commercial use, redistribution, model extraction, or derivative works without written permission are prohibited.
- **Source Code:** The underlying source code, frozen model bundles, training pipelines, and literature-mining scripts are available from the corresponding authors upon reasonable academic request (`miaorunpeng@tyust.edu.cn`).

---

## Citation

If you use **MgAlloy-PIML Studio** in your research, please cite:

```text
Miao, R., Yang, C., Liu, S., Zhang, X., Huo, D., Zhao, Z., Zhang, G., Bai, P. & Li, J.
Conformal physics-informed machine learning for inverse design of wrought magnesium alloys (2026).
```

```bibtex
@article{miao2026conformal,
  title   = {Conformal physics-informed machine learning for inverse design of wrought magnesium alloys},
  author  = {Runpeng Miao et al.},
  year    = {2026},
  note    = {Software: MgAlloy-PIML Studio v1.0}
}
```
