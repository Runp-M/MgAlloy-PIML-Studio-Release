"""LLM literature-mining prompt template, JSON Schema, and programmatic QC gates.

Encapsulates the exact extraction specification used to assemble the independent
paper-level blind-test dataset (47 records across 13 withheld publications).

Usage:
    python llm_extraction_spec.py --export-dir ./outputs/llm_spec
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict

MODEL_CONFIG: Dict[str, Any] = {
    "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "provider": "NVIDIA NIM API",
    "temperature": 0.1,
    "top_p": 0.95,
    "max_tokens": 16384,
    "tail_preserving_truncation_chars": 52000,
    "truncation_split_ratio": "70% head + 30% tail",
}

SYSTEM_PROMPT: str = (
    "You are a precise scientific data extraction engine for magnesium alloys. "
    "Output ONLY a valid JSON array."
)

USER_PROMPT_TEMPLATE: str = """You are an ultra-strict materials science data curation engine building an independent external blind-test dataset for wrought/heat-treated Magnesium (Mg) alloys (Subset A1 validation).

### Objective
Extract ALL distinct room-temperature uniaxial tensile experimental conditions from the provided paper into a strict JSON array of flat objects, while rigorously auditing whether each row complies with our Subset A1 domain rules.

### CRITICAL DOMAIN & ACCURACY RULES (ZERO HALLUCINATION)
1. **Row Granularity**:
   - Each JSON object MUST represent ONE unique experimental condition (unique composition + heat-treatment/extrusion schedule + tensile condition).
   - If a paper tests multiple alloy compositions, extrusion temperatures, extrusion ratios, or aging times, output one separate JSON object per condition.
   - If tensile tests were performed along multiple directions on an extruded bar/profile, prioritize the Extrusion Direction (ED) and record `test_direction` accurately (`"ED"`, `"TD"`, `"ND"`, `"Cast"`, or `"Unknown"`).
   - ONLY extract **room-temperature (~20-25°C) uniaxial TENSILE** tests. Skip compression tests, elevated-temperature tensile tests, or hardness-only conditions.

2. **Chemical Composition (STRICT 12-Element A1 Space, in wt.%)**:
   - Allowed A1 elements ONLY: `Mg, Nd, Ce, Zn, Al, Zr, Mn, Y, Gd, Cu, Dy, Er`.
   - Always report concentrations in **weight percent (wt.%)**. Prefer **measured (ICP-AES/ICP-OES)** composition if available; otherwise use nominal composition and note this in `composition_basis`.
   - If the paper reports atomic percent (`at.%`), convert carefully to `wt.%` and set `composition_unit_in_paper: "at.% (converted)"`; otherwise `"wt.%"`.
   - For any of the 11 solute elements NOT present in the alloy, set its value to `0.0`. Set `Mg` to `100.0 - sum(other elements)` (rounded to 3 decimals).
   - **Out-of-domain elements check**: If the alloy contains ANY deliberate alloying addition (`> 0.05 wt.%`) OUTSIDE those 12 elements (e.g., `Sn, Ca, Li, Ag, La, Sc, Si, Bi, Sr, Sm, Ga, Ho, Ti, Fe, Ni`) OR ceramic/particle reinforcements (`SiC, TiB2, Al2O3, CNTs, graphene`), set `"has_out_of_domain_elements": true` and list them in `"out_of_domain_elements"` (e.g., `"Ca=0.5, Sn=1.0"`). Otherwise set `false` and `null`.

3. **Processing Parameters (CRITICAL: Distinguish `0` vs `null`)**:
   - We model ONLY 8 exact numeric process parameters:
     * `Solution_Temp(°C)`, `Solution_Time(h)`
     * `Homogenization_Temp(°C)`, `Homogenization_Time(h)`
     * `Extrusion_Temp(°C)`, `Extrusion_Ratio`
     * `Aging_Temp(°C)`, `Aging_Time(h)`
   - **STRICT `0` vs `null` RULE**:
     * Put **`0`** ONLY if that processing step was **EXPLICITLY NOT PERFORMED** (e.g., as-extruded / T4 without aging -> `Aging_Temp(°C): 0, Aging_Time(h): 0`; cast + T6 without extrusion -> `Extrusion_Temp(°C): 0, Extrusion_Ratio: 0`; direct extrusion without homogenization -> `Homogenization_Temp(°C): 0, Homogenization_Time(h): 0`).
     * Put **`null`** if that processing step **WAS PERFORMED** (e.g., the text says "homogenized", "solution-treated", or "peak-aged"), **but the exact temperature, time, or extrusion ratio is NOT stated** in the text/tables. NEVER guess, assume, or fill `0` for a performed step with missing numbers!
   - **Unit Conversions**:
     * Convert all durations to **hours (`h`)**: e.g., `30 min -> 0.5`, `15 min -> 0.25`, `10 min -> 0.167`.
     * `Extrusion_Ratio` MUST be the dimensionless area reduction ratio (e.g., `16`, `25`, `10.5`). NEVER confuse extrusion speed (`mm/s` or `m/min`) with `Extrusion_Ratio`!
   - **Homogenization vs. Solution Treatment Distinction**:
     * Heat treatment performed on the as-cast ingot *before* extrusion -> put in `Homogenization_Temp(°C)` / `Homogenization_Time(h)` (if only a brief billet preheating <= 1 h at the extrusion temperature immediately prior to extrusion, note it in `verbatim_evidence` and put `Homogenization = 0` unless explicitly described as homogenization).
     * Heat treatment explicitly described as solid-solution treatment (`T4`, or pre-aging solution treatment after casting/extrusion) -> put in `Solution_Temp(°C)` / `Solution_Time(h)`.
   - **Route Validity Audit (`route_is_valid_A1`)**:
     * Set `"route_is_valid_A1": true` ONLY for: conventional casting -> optional single-stage homogenization and/or single-stage solution treatment -> optional single-pass conventional hot extrusion -> optional single-stage isothermal aging.
     * Set `"route_is_valid_A1": false` (and explain in `exclusion_reason`) if the sample underwent ANY of: **hot/cold rolling, forging/MDF, ECAP, HPT, rotary swaging, pre-stretching/pre-compression/pre-straining, two-stage or multi-stage aging, two-stage homogenization/solution, re-extrusion / multi-pass extrusion, additive manufacturing (LPBF/WAAM), powder metallurgy, rapid solidification, or composite fabrication**.

4. **Mechanical Properties (EXACT Numbers ONLY)**:
   - Extract exact numerical mean values of `UTS(MPa)`, `YS(MPa)`, and `EL(%)` directly stated in the abstract, main text, or tables.
   - **DO NOT eyeball or guess numbers from stress-strain plots or unlabeled bar charts!** If a property is only shown in a plot without exact printed numbers, set that property to `null` and set `data_source_type: "Plot_Only"`. Otherwise set `"Table_or_Text"`.

5. **Output Format**:
   - Return ONLY a valid raw JSON array `[ { ... }, ... ]`. No markdown fences, no commentary.
   - If the paper contains NO room-temperature uniaxial tensile data at all, return an empty array `[]`.

### Paper Text:
{cleaned_paper_text}
"""

RECORD_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "WroughtMgExternalBlindTestRecord",
    "description": "Schema for LLM-extracted room-temperature uniaxial tensile records aligned with Subset A1.",
    "type": "array",
    "items": {
        "type": "object",
        "required": [
            "DOI", "Year", "Alloy_Name",
            "Mg", "Nd", "Ce", "Zn", "Al", "Zr", "Mn", "Y", "Gd", "Cu", "Dy", "Er",
            "Solution_Temp(°C)", "Solution_Time(h)",
            "Homogenization_Temp(°C)", "Homogenization_Time(h)",
            "Extrusion_Temp(°C)", "Extrusion_Ratio",
            "Aging_Temp(°C)", "Aging_Time(h)",
            "UTS(MPa)", "YS(MPa)", "EL(%)",
            "has_out_of_domain_elements", "out_of_domain_elements",
            "route_is_valid_A1", "is_room_temp_tensile", "test_direction",
            "data_source_type", "composition_basis", "composition_unit_in_paper",
            "exclusion_reason", "data_source_location", "verbatim_evidence",
        ],
        "properties": {
            "DOI": {"type": ["string", "null"]},
            "Year": {"type": ["integer", "null"]},
            "Alloy_Name": {"type": "string"},
            "Mg": {"type": "number", "minimum": 0, "maximum": 100},
            "Nd": {"type": "number", "minimum": 0},
            "Ce": {"type": "number", "minimum": 0},
            "Zn": {"type": "number", "minimum": 0},
            "Al": {"type": "number", "minimum": 0},
            "Zr": {"type": "number", "minimum": 0},
            "Mn": {"type": "number", "minimum": 0},
            "Y": {"type": "number", "minimum": 0},
            "Gd": {"type": "number", "minimum": 0},
            "Cu": {"type": "number", "minimum": 0},
            "Dy": {"type": "number", "minimum": 0},
            "Er": {"type": "number", "minimum": 0},
            "Solution_Temp(°C)": {"type": ["number", "null"]},
            "Solution_Time(h)": {"type": ["number", "null"]},
            "Homogenization_Temp(°C)": {"type": ["number", "null"]},
            "Homogenization_Time(h)": {"type": ["number", "null"]},
            "Extrusion_Temp(°C)": {"type": ["number", "null"]},
            "Extrusion_Ratio": {"type": ["number", "null"]},
            "Aging_Temp(°C)": {"type": ["number", "null"]},
            "Aging_Time(h)": {"type": ["number", "null"]},
            "UTS(MPa)": {"type": ["number", "null"]},
            "YS(MPa)": {"type": ["number", "null"]},
            "EL(%)": {"type": ["number", "null"]},
            "has_out_of_domain_elements": {"type": "boolean"},
            "out_of_domain_elements": {"type": ["string", "null"]},
            "route_is_valid_A1": {"type": "boolean"},
            "is_room_temp_tensile": {"type": "boolean"},
            "test_direction": {"type": "string", "enum": ["ED", "TD", "ND", "Cast", "Unknown"]},
            "data_source_type": {"type": "string", "enum": ["Table_or_Text", "Plot_Only"]},
            "composition_basis": {"type": "string", "enum": ["Measured_ICP", "Measured_XRF", "Nominal"]},
            "composition_unit_in_paper": {"type": "string", "enum": ["wt.%", "at.% (converted)"]},
            "exclusion_reason": {"type": ["string", "null"]},
            "data_source_location": {"type": "string"},
            "verbatim_evidence": {"type": "string"},
        },
        "additionalProperties": False,
    },
}

PROGRAMMATIC_QC_GATES: Dict[str, Any] = {
    "composition_sum_wt_pct": [98.5, 101.5],
    "min_mg_wt_pct": 70.0,
    "exclude_out_of_domain_elements": True,
    "require_valid_A1_route": True,
    "require_room_temp_tensile": True,
    "exclude_plot_only": True,
    "exclude_transverse_direction": True,
    "require_paired_process_variables": True,
    "max_extrusion_ratio_in_domain": 55.0,
    "mechanical_sanity_bounds": {
        "UTS_MPa": [50.0, 650.0],
        "YS_MPa_min": 10.0,
        "YS_leq_UTS": True,
        "EL_pct": [0.1, 65.0],
    },
    "training_overlap_exclusion": {
        "solute_L1_wt_pct_lt": 0.5,
        "abs_UTS_diff_MPa_leq": 3.0,
        "abs_ER_diff_leq": 1.0,
        "abs_Aging_Temp_diff_C_leq": 5.0,
    },
}


def build_prompt(cleaned_paper_text: str) -> str:
    """Format the user extraction prompt for a cleaned publication text."""
    return USER_PROMPT_TEMPLATE.format(cleaned_paper_text=cleaned_paper_text)


def main():
    parser = argparse.ArgumentParser(description="Inspect or export LLM extraction prompt and schema.")
    parser.add_argument("--export-dir", default=None, help="Optional directory to write JSON schema and prompt.")
    args = parser.parse_args()

    if args.export_dir:
        out = Path(args.export_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "record_schema.json").write_text(
            json.dumps(RECORD_SCHEMA, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out / "qc_gates.json").write_text(
            json.dumps(PROGRAMMATIC_QC_GATES, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out / "extraction_prompt.txt").write_text(USER_PROMPT_TEMPLATE, encoding="utf-8")
        print(f"Exported schema, QC gates, and prompt template to {out}")
    else:
        print(json.dumps({"model_config": MODEL_CONFIG, "qc_gates": PROGRAMMATIC_QC_GATES}, indent=2))


if __name__ == "__main__":
    main()
