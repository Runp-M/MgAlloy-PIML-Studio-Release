# MgAlloy-PIML Studio v1.0

**Conformal Physics-Informed Machine Learning Workstation for Wrought Magnesium Alloys**

MgAlloy-PIML Studio is a desktop and web platform for mechanical property prediction, thermodynamic safety auditing, and risk-aware inverse design of wrought magnesium alloys. It combines a 25xXGBoost and 15xHybrid surrogate ensemble, group-aware split conformal uncertainty quantification, and TCMG8 CALPHAD thermodynamics.

---

## Access & Download

* **Windows Desktop Installer (.exe):** Download the latest installer from the [**Releases**](https://github.com/Runp-M/MgAlloy-PIML-Studio-Release/releases/latest) page on the right.
* **Online Web Workstation:** Launch directly in your browser at `(https://mgalloy-piml-studio-yv39jtcpsvcanfegilhypx.streamlit.app/)`.
* **Zenodo Archive (Optional):** `***`

> **Note:** This repository hosts the public release installer, documentation, and license only. Source code is not published here (see **Code Availability** below).

---

## Core Modules

| Module | Function |
| :--- | :--- |
| **Overview** | Displays the active alloy recipe in strength-ductility space against the calibrated wrought Mg literature corpus. |
| **01 · Forward Prediction** | Predicts UTS, YS, elongation, and specific UTS with 80%/90% marginal and joint conformal floors, applicability domain (5-NN) checks, and CSV audit export. |
| **02 · Synergy & Melting** | Evaluates the symbolic synergy descriptor ($\Phi_{\text{HT}}$), incipient-melting safety margins against equilibrium and Scheil solidus limits, adiabatic extrusion heating, and live TCMG8 phase diagnostics. |
| **03 · Inverse Design** | Screens 5,000 applicability-domain-safe Mg-Gd-Y-Zn-Zr candidates under custom UTS, elongation, and Gd constraints, with `TC_Requests.csv` export. |
| **04 · Mechanism (SHAP)** | Provides exact TreeSHAP feature attribution, metallurgical root-cause synthesis, one-variable What-If sensitivity sweeps, and thermally safe process route optimization. |

---

## System Requirements & Installation (Windows)

* **Operating System:** Windows 10 or Windows 11 (64-bit)
* **Runtime:** Standalone installer; no local Python environment is required.
* **Optional Live CALPHAD Mode:** To enable the **Live TC-Python (TCMG8)** toggle inside the desktop application, a licensed local installation of **Thermo-Calc 2025b** with the **TCMG8** database is required. Without Thermo-Calc installed, the software automatically runs with the built-in TCMG8-trained IDW-KNN proxy.

### Installation Steps

1. Go to the [**Releases**](https://github.com/Runp-M/MgAlloy-PIML-Studio-Release/releases) page and download the `.exe` installer under **Assets**.
2. Run the installer and follow the setup wizard.
3. Launch **MgAlloy-PIML Studio** from the desktop shortcut or Start Menu.

---

## Screenshots

![Explore the four design modules](assets/MgAlloy-Studio-4K.png)
Open the interactive demo
<details>
<summary>View all five screenshots</summary>
The examples use Candidate #3 (T4 Balanced). Inverse design screens a separate candidate pool independently of the sidebar recipe.
Recipe and strength–ductility map
![Recipe and strength–ductility map](assets/studio.jpg)
Predicted properties and domain warning
![Predicted properties and domain warning](assets/prediction.jpg)
Synergy and thermal safety
![Synergy and thermal safety](assets/thermal.jpg)
Inverse design and Pareto front
![Inverse design and Pareto front](assets/screening.jpg)
SHAP contributions to predicted UTS
![SHAP contributions to predicted UTS](assets/feature-effects.jpg)
</details>
---

## Code Availability & License

* **License:** Copyright (c) 2026 Runpeng Miao. All rights reserved. Distributed under the [Restricted Academic Research License](./LICENSE). This software is provided strictly for non-commercial academic research and peer review. Commercial use, redistribution, model extraction, or derivative works without written permission are prohibited.
* **Source Code:** The underlying source code is available from the corresponding author upon reasonable academic request (`miaorunpeng@tyust.edu.cn`).

---

## Citation

## Citation

If you use MgAlloy-PIML Studio in your research, please cite:

```text
Runpeng Miao. et al. Conformal physics-informed machine learning for uncertainty-calibrated inverse design of wrought magnesium alloys.2026.
