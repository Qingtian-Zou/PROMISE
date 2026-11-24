#!/usr/bin/env python
"""Standalone: rewrite 10x ``features.tsv.gz`` -> ``features_ensembl.tsv.gz``.

Depend on: pandas mygene

This is a self-contained tool, deliberately **kept outside the ``triomics`` /
``scripts`` project code** so its only heavy dependency -- ``mygene`` (which hits
an online gene-annotation service) -- does not leak into the model/runtime
environment. Run it once, offline from training, to pre-bake the Ensembl-id
feature tables that ``scripts/convert_to_h5ad.py`` then consumes.

What it does for each ``features.tsv.gz`` found under a folder:

  * Column 1 (protein id) is rewritten to a stable Ensembl gene id.
  * Antibody Capture (protein) rows are cleaned (trailing barcode/isoform
    suffixes stripped), remapped through a curated alias table, then resolved
    via mygene. Isotype / Fc / TCR-complex controls are dropped to ``None``.
  * Rows that cannot be resolved keep an empty id; downstream conversion drops
    empty-Ensembl rows.

The output ``features_ensembl.tsv.gz`` is written next to each input, with the
same headerless, tab-separated, 3-column 10x layout.

Usage:
    python tools/features_to_ensembl.py <folder>
    python tools/features_to_ensembl.py <folder> --force --species human
    python tools/features_to_ensembl.py <folder> --suffix-regex '<regex>'

Install deps (in an isolated env):
    pip install -r tools/requirements.txt
"""

from __future__ import annotations

import argparse
import re
import sys
import mygene
from pathlib import Path

import pandas as pd

# Reuse the project's single authoritative control-antibody predicate. gene_ids.py is a
# lightweight, mygene-free module, so this one-directional tools→triomics import does not
# breach the isolation that keeps mygene out of the runtime env.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triomics.data.gene_ids import _is_control_protein_name  # noqa: E402


# Curated alias table: maps cleaned antibody names to the symbol of the gene
# that encodes the target, where the surface-marker name differs from the gene.
MANUAL_FIX: dict[str, str] = {
    # ---- Dual-species hybrid panel (human/mouse cross-reactive) ----
    "human_mouse.CD278": "ICOS",
    "human_mouse.integrin.b7": "ITGB7",
    "human_mouse.CD49f": "ITGA6",
    "human_mouse.CD44": "CD44",
    "human_mouse.Mac.2": "LGALS3",
    "human_mouse.CD45R_B220": "PTPRC",
    # ---- Compound barcode / truncated commercial surface panel ----
    "LOX.1": "OLR1",
    "b2.microglobulin": "B2M",
    "HLA.E": "HLA-E",
    "CD326": "EPCAM",
    "Galectin.9": "LGALS9",
    "CD201": "PROCR",
    "Cadherin.11": "CDH11",
    "Notch.1": "NOTCH1",
    "Notch.3": "NOTCH3",
    "Folate.Receptor.b": "FOLR2",
    "TIM.4": "TIMD4",
    "CD307c_FcRL3": "FCRL3",
    "CD57.Recombinant": "B3GAT1",
    "CD105": "ENG",
    "TNF.a": "TNF",
    "VEGFR.3": "FLT4",
    "Lymphotoxin.b.Receptor": "LTBR",
    # ---- Classical surface marker vs. transcript mismatches ----
    "CD20": "MS4A1",
    "CD21": "CR2",
    "CD16": "FCGR3A",
    "CD56": "NCAM1",
    "CD15": "FUT4",
    "CD38": "CD38",
    "CD45": "PTPRC",
    "CD141": "THBD",
    "CD303": "CLEC4C",
    "CD304": "NRP1",
    "MMR": "MRC1",
    "CD1a": "CD1A",
    "CD33": "CD33",
    "CD34": "CD34",
    "CD36": "CD36",
    "CD3E": "CD3E",
    "HLA-DRA": "HLA-DRA",
    # ---- Clinical aliases / historic synonyms / acronyms ----
    "PD1": "PDCD1",
    "OX40L": "TNFSF4",
    "podoplanin": "PDPN",
    "Podoplanin": "PDPN",
    "langerin": "CD207",
    "Podocalyxin": "PODXL",
    "c-Met": "MET",
    "LIGHT": "TNFSF14",
    "DR3": "TNFRSF25",
    "B7-H4": "VTCN1",
    "B7.H4": "VTCN1",
    "ICOSLG": "ICOSLG",
    "NKp46": "NCR1",
    "phosphoTau": "MAPT",
    "CD199": "CCR9",
    "CD198": "CCR8",
    # ---- Multimeric complexes & heterodimer representatives ----
    "CEACAM1/5/6": "CEACAM1",
    "HLA-DR": "HLA-DRA",
    "HLA-ABC": "HLA-A",
    "IgD": "IGHD",
    # ---- Protein isoform splice variants collapsed to single gene ----
    "CD45RA": "PTPRC",
    "CD45RO": "PTPRC",
    "CD45RB": "PTPRC",
}

# Control antibodies (isotype / IgG-Fc / negative / TCR complexes) have no single
# steady-state transcript target and are dropped to None — detected by the one
# authoritative predicate ``_is_control_protein_name`` (shared with the data loader).

# Default trailing-suffix stripper for protein names: drops a trailing "-1"/"_2".
DEFAULT_SUFFIX_REGEX = r"[-_]\d+$"

# Matches a standard human Ensembl gene id.
ENSEMBL_PATTERN = r"^ENSG\d+"


def _parse_mygene_results(results) -> dict[str, str | None]:
    """Collapse mygene querymany output to {query -> first Ensembl gene id}."""
    mapping: dict[str, str | None] = {}
    for item in results:
        query_gene = item["query"]
        ens_id = None
        if "ensembl" in item:
            ens_field = item["ensembl"]
            if isinstance(ens_field, list):
                ens_id = ens_field[0].get("gene")
            elif isinstance(ens_field, dict):
                ens_id = ens_field.get("gene")
        if ens_id and "." in ens_id:
            ens_id = ens_id.split(".")[0]
        if query_gene not in mapping or mapping[query_gene] is None:
            mapping[query_gene] = ens_id
    return mapping

# # Only map protein names to ensemble id, the gene names will be mapped later.
def features_to_ensembl(
    file_path: str | Path,
    manual_fix: dict[str, str] = MANUAL_FIX,
    species: str = "human",
    suffix_regex: str = DEFAULT_SUFFIX_REGEX,
) -> pd.DataFrame:
    """Read a ``features.tsv.gz`` and return it with column 1 set to Ensembl ids.

    Only Antibody Capture (protein) names are mapped and resolved via mygene; 
    Gene Expression rows are left completely untouched as-is. Returns the full
    3-column frame (``ensembl_id``, ``feature_name``, ``feature_type``).
    """

    def clean_name(x):
        if pd.isna(x):
            return x
        return re.sub(suffix_regex, "", str(x))

    print(f"[features_to_ensembl] reading {file_path}")
    df = pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        compression="gzip",
        dtype=str,
        keep_default_na=False,
    )
    df.columns = ["ensembl_id", "feature_name", "feature_type"]

    df["is_already_ensembl"] = df["ensembl_id"].str.match(ENSEMBL_PATTERN, na=False)

    mg = mygene.MyGeneInfo()

    # ---- Gene Expression (RNA) ----
    # Skipped: only mapping protein names to ensembl, not gene names.

    # ---- Antibody Capture (protein) ----
    is_protein = df["feature_type"] == "Antibody Capture"
    df_prot = df[is_protein].copy()

    df_prot["cleaned_raw_name"] = df_prot["feature_name"].apply(clean_name)
    df_prot["matched_gene"] = df_prot["cleaned_raw_name"].map(manual_fix)
    df_prot["matched_gene"] = df_prot["matched_gene"].fillna(df_prot["cleaned_raw_name"])

    # One authoritative control predicate (shared with the loader) — drops isotype /
    # IgG-Fc / negative / TCR controls by name; they get an empty id.
    is_noise = df_prot["feature_name"].map(_is_control_protein_name)

    to_query = df_prot[~is_noise & ~df_prot["is_already_ensembl"]]
    unique_prot_genes = to_query["matched_gene"].dropna().unique().tolist()
    prot_map: dict[str, str | None] = {}
    if unique_prot_genes:
        print(
            f"[features_to_ensembl] resolving {len(unique_prot_genes)} protein "
            "targets..."
        )
        prot_results = mg.querymany(
            unique_prot_genes,
            scopes="symbol,alias,prev_symbol",
            fields="ensembl.gene",
            species=species,
            verbose=False,
        )
        prot_map = _parse_mygene_results(prot_results)

    df_prot["final_id"] = None
    # Already-Ensembl protein rows keep their id.
    keep = ~is_noise & df_prot["is_already_ensembl"]
    df_prot.loc[keep, "final_id"] = df_prot.loc[keep, "ensembl_id"]
    # Resolved-by-lookup protein rows.
    looked_up = ~is_noise & ~df_prot["is_already_ensembl"]
    df_prot.loc[looked_up, "final_id"] = df_prot.loc[looked_up, "matched_gene"].map(
        prot_map
    )

    df.loc[is_protein, "ensembl_id"] = df_prot["final_id"]

    out = df[["ensembl_id", "feature_name", "feature_type"]].copy()
    
    # Only blank out IDs for protein rows that failed to map to a valid Ensembl pattern
    invalid_protein = is_protein & ~out["ensembl_id"].str.match(ENSEMBL_PATTERN, na=False)
    out.loc[invalid_protein, "ensembl_id"] = None
    
    n_unmapped = int(out["ensembl_id"].isna().sum())
    print(
        f"[features_to_ensembl] done: {len(out)} rows, {n_unmapped} left unmapped."
    )
    return out


# def features_to_ensembl(
#     file_path: str | Path,
#     manual_fix: dict[str, str] = MANUAL_FIX,
#     species: str = "human",
#     suffix_regex: str = DEFAULT_SUFFIX_REGEX,
# ) -> pd.DataFrame:
#     """Read a ``features.tsv.gz`` and return it with column 1 set to Ensembl ids.

#     Gene Expression rows already carrying a valid Ensembl id are kept without a
#     network lookup; everything else is resolved via mygene. Returns the full
#     3-column frame (``ensembl_id``, ``feature_name``, ``feature_type``).
#     """

#     def clean_name(x):
#         if pd.isna(x):
#             return x
#         return re.sub(suffix_regex, "", str(x))

#     print(f"[features_to_ensembl] reading {file_path}")
#     df = pd.read_csv(
#         file_path,
#         sep="\t",
#         header=None,
#         compression="gzip",
#         dtype=str,
#         keep_default_na=False,
#     )
#     df.columns = ["ensembl_id", "feature_name", "feature_type"]

#     df["is_already_ensembl"] = df["ensembl_id"].str.match(ENSEMBL_PATTERN, na=False)

#     mg = mygene.MyGeneInfo()

#     # ---- Gene Expression (RNA) ----
#     is_rna = df["feature_type"] == "Gene Expression"
#     unmapped_rna_idx = df[is_rna & ~df["is_already_ensembl"]].index
#     unique_rna_genes = (
#         df.loc[unmapped_rna_idx, "feature_name"].dropna().unique().tolist()
#     )
#     if unique_rna_genes:
#         print(
#             f"[features_to_ensembl] resolving {len(unique_rna_genes)} RNA symbols "
#             "without an Ensembl id..."
#         )
#         rna_results = mg.querymany(
#             unique_rna_genes,
#             scopes="symbol,alias",
#             fields="ensembl.gene",
#             species=species,
#             verbose=False,
#         )
#         rna_map = _parse_mygene_results(rna_results)
#         df.loc[unmapped_rna_idx, "ensembl_id"] = df.loc[
#             unmapped_rna_idx, "feature_name"
#         ].map(rna_map)
#     else:
#         print("[features_to_ensembl] all RNA rows already have Ensembl ids.")

#     # Blank out any RNA ids that still don't look like an Ensembl gene.
#     still_invalid_rna = is_rna & ~df["ensembl_id"].str.match(ENSEMBL_PATTERN, na=False)
#     df.loc[still_invalid_rna, "ensembl_id"] = None

#     # ---- Antibody Capture (protein) ----
#     is_protein = df["feature_type"] == "Antibody Capture"
#     df_prot = df[is_protein].copy()

#     df_prot["cleaned_raw_name"] = df_prot["feature_name"].apply(clean_name)
#     df_prot["matched_gene"] = df_prot["cleaned_raw_name"].map(manual_fix)
#     df_prot["matched_gene"] = df_prot["matched_gene"].fillna(df_prot["cleaned_raw_name"])

#     # One authoritative control predicate (shared with the loader) — drops isotype /
#     # IgG-Fc / negative / TCR controls by name; they get an empty id.
#     is_noise = df_prot["feature_name"].map(_is_control_protein_name)

#     to_query = df_prot[~is_noise & ~df_prot["is_already_ensembl"]]
#     unique_prot_genes = to_query["matched_gene"].dropna().unique().tolist()
#     prot_map: dict[str, str | None] = {}
#     if unique_prot_genes:
#         print(
#             f"[features_to_ensembl] resolving {len(unique_prot_genes)} protein "
#             "targets..."
#         )
#         prot_results = mg.querymany(
#             unique_prot_genes,
#             scopes="symbol,alias,prev_symbol",
#             fields="ensembl.gene",
#             species=species,
#             verbose=False,
#         )
#         prot_map = _parse_mygene_results(prot_results)

#     df_prot["final_id"] = None
#     # Already-Ensembl protein rows keep their id.
#     keep = ~is_noise & df_prot["is_already_ensembl"]
#     df_prot.loc[keep, "final_id"] = df_prot.loc[keep, "ensembl_id"]
#     # Resolved-by-lookup protein rows.
#     looked_up = ~is_noise & ~df_prot["is_already_ensembl"]
#     df_prot.loc[looked_up, "final_id"] = df_prot.loc[looked_up, "matched_gene"].map(
#         prot_map
#     )

#     df.loc[is_protein, "ensembl_id"] = df_prot["final_id"]

#     out = df[["ensembl_id", "feature_name", "feature_type"]].copy()
#     out.loc[~out["ensembl_id"].str.match(ENSEMBL_PATTERN, na=False), "ensembl_id"] = None
#     n_unmapped = int(out["ensembl_id"].isna().sum())
#     print(
#         f"[features_to_ensembl] done: {len(out)} rows, {n_unmapped} left unmapped."
#     )
#     return out


def process_folder(
    folder: Path,
    species: str,
    suffix_regex: str,
    force: bool,
) -> None:
    inputs = sorted(folder.rglob("features.tsv.gz"))
    if not inputs:
        sys.exit(f"No 'features.tsv.gz' found under {folder}")

    print(f"Found {len(inputs)} features.tsv.gz file(s) under {folder}\n")
    for file_path in inputs:
        out_path = file_path.with_name("features_ensembl.tsv.gz")
        if out_path.exists() and not force:
            print(f"[skip] {out_path} already exists (use --force to overwrite)\n")
            continue
        df = features_to_ensembl(
            file_path=file_path,
            species=species,
            suffix_regex=suffix_regex,
        )
        df.to_csv(
            out_path,
            sep="\t",
            header=False,
            index=False,
            compression="gzip",
        )
        print(f"[wrote] {out_path}\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Scan a folder for 10x 'features.tsv.gz' files and write "
            "'features_ensembl.tsv.gz' next to each (column 1 -> Ensembl ids)."
        )
    )
    p.add_argument(
        "folder",
        type=Path,
        help="Folder to scan recursively for features.tsv.gz files.",
    )
    p.add_argument(
        "--species",
        default="human",
        help="Species passed to mygene (default: human).",
    )
    p.add_argument(
        "--suffix-regex",
        default=DEFAULT_SUFFIX_REGEX,
        help=(
            "Regex stripping trailing barcode/isoform suffixes from protein "
            r"names before alias lookup (default: %(default)r). For "
            "spatial-CITE-seq panels use e.g. "
            r"'(\.[ATGCN]+)$|(\.\.[A-Za-z0-9_()\-./]+)$'."
        ),
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing features_ensembl.tsv.gz files.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.folder.is_dir():
        sys.exit(f"Not a directory: {args.folder}")
    process_folder(
        folder=args.folder,
        species=args.species,
        suffix_regex=args.suffix_regex,
        force=args.force,
    )


if __name__ == "__main__":
    main()
