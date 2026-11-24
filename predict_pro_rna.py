import os
import sys
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.stats
import torch

sys.path.insert(0, ".")

from triomics.data import (
    PreprocStats,
    apply_standardize_joint,
    apply_standardize_protein,
    apply_standardize_rna,
    read_sample,
)
from triomics.models import TriOmicsFM
from triomics.models.triomics_fm import LossWeights


def write_output(
    adata_in: ad.AnnData,
    named_arrays: dict[str, np.ndarray],
    out_path: Path,
    *,
    provenance: dict[str, Any],
    gene_ids: list[str],
    gene_symbols: list[str],
    protein_ids: list[str],
    protein_symbols: list[str],
    rna_scale: str = "raw_counts",
    protein_scale: str = "raw_counts",
) -> None:
    adata_out = adata_in.copy()
    for name, arr in named_arrays.items():
        adata_out.obsm[name] = arr

    if any(k.startswith("r_from_") for k in named_arrays):
        adata_out.uns["triomics_rna_names"] = {
            "ensembl_id": list(gene_ids),
            "symbol": list(gene_symbols),
        }
    if any(k.startswith("p_from_") for k in named_arrays):
        adata_out.uns["triomics_protein_names"] = {
            "ensembl_id": list(protein_ids),
            "symbol": list(protein_symbols),
        }
    adata_out.uns["triomics_infer"] = {
        **provenance,
        "rna_scale": rna_scale,
        "protein_scale": protein_scale,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata_out.write_h5ad(out_path)
    print(f"Saved inference AnnData to {out_path}")


# 1. Environment and Argument Parsing
raw_args = sys.argv[1:]
if not raw_args:
    sys.exit("Usage: python predict_pro_rna.py <lib> <h5_path> [--joint] [--model-version <ver>]")

lib = raw_args[0]
remaining_args = raw_args[1:]

use_joint = "--joint" in remaining_args

model_version = os.environ.get("model_version", "pretrained_v2")
if "--model-version" in remaining_args:
    mv_idx = remaining_args.index("--model-version")
    if mv_idx + 1 < len(remaining_args):
        model_version = remaining_args[mv_idx + 1]
        del remaining_args[mv_idx : mv_idx + 2]

pos = [a for a in remaining_args if not a.startswith("--")]
if not pos:
    sys.exit("Error: Missing positional argument for <h5_path>")
h5_path = Path(pos[0])

print(f"Model version: {model_version}")
print(f"use_joint: {use_joint}")

test_dir_save = h5_path.parent / h5_path.stem.replace("_", " ")
test_dir_save.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Model & Checkpoint Loading
model_dir = Path(f"runs/triomics_{model_version}")
stats = PreprocStats.load(model_dir / "preproc_stats.npz")
ckpt = torch.load(model_dir / "ckpt_best.pt", map_location=DEVICE, weights_only=False)
mcfg, lcfg = ckpt["config"]["model"], ckpt["config"]["loss"]

m = TriOmicsFM(
    D=int(mcfg["D"]),
    n_joint=stats.n_joint,
    n_protein=stats.n_protein,
    n_genes=stats.n_genes,
    enc_p_hidden=tuple(mcfg["enc_p_hidden"]),
    enc_r_hidden=tuple(mcfg["enc_r_hidden"]),
    dec_r_hidden=int(mcfg["dec_r_hidden"]),
    dec_p_hidden=int(mcfg["dec_p_hidden"]),
    dropout=float(mcfg.get("dropout", 0.0)),
    tau_init=float(lcfg["tau_init"]),
    theta_min=float(lcfg["theta_min"]),
    loss_weights=LossWeights(
        float(lcfg["lambda_R_NB"]),
        float(lcfg["lambda_P_NB"]),
        float(lcfg["lambda_align"]),
    ),
)
m.load_state_dict(ckpt["model_state"])
m.to(DEVICE).eval()

# 3. Read Test/Predict Sample
rec_test = read_sample(
    h5_path.with_suffix(".h5ad"),
    joint_cache_path=Path("data/embeddings") / lib / "joint.npz" if use_joint else None,
    gene_vocab=stats.gene_vocab,
    protein_vocab=stats.protein_vocab,
    require_joint=use_joint,
    require_protein=False,
)
n = len(rec_test["barcodes"])
latents, zhat = {}, {}

# Safely check whether protein measurements exist
has_protein = (
    rec_test.get("protein_present") is not None
    and len(rec_test["protein_present"]) > 0
    and np.any(rec_test["protein_present"])
    and rec_test.get("protein") is not None
)

# 4. Encoders Forward Pass
with torch.no_grad():
    if use_joint:
        j = torch.from_numpy(apply_standardize_joint(rec_test["joint"], stats)).to(DEVICE)
        latents["z_ri"], zhat["zhat_ri"] = m.encode_ri(j)

    if has_protein:
        pp = rec_test["protein_present"]
        pm = torch.from_numpy(pp).to(DEVICE).bool().unsqueeze(0).expand(n, -1)
        latents["z_p"], zhat["zhat_p"] = m.encode_p(
            torch.from_numpy(apply_standardize_protein(rec_test["protein"], stats, pp)).to(DEVICE),
            pm,
        )

    rp = rec_test["rna_present"]
    rm = torch.from_numpy(rp).to(DEVICE).bool().unsqueeze(0).expand(n, -1)
    latents["z_r"], zhat["zhat_r"] = m.encode_r(
        torch.from_numpy(apply_standardize_rna(rec_test["rna"], stats, rp)).to(DEVICE),
        rm,
    )

# 5. Decoders Forward Pass
preds = {}
with torch.no_grad():
    prot_raw = (
        torch.from_numpy(rec_test["protein"]).to(DEVICE).sum(-1, keepdim=True)
        if has_protein
        else None
    )
    rna_raw = torch.from_numpy(rec_test["rna"].astype(np.float32)).to(DEVICE).sum(-1, keepdim=True)

    for src, z in latents.items():
        preds[(src, "rna")] = (m.dec_r(z).mu * rna_raw).cpu().numpy()
        if prot_raw is not None:
            preds[(src, "protein")] = (m.dec_p(z).mu * prot_raw).cpu().numpy()
        else:
            preds[(src, "protein")] = m.dec_p(z).mu.cpu().numpy()

# 6. Evaluation, DataFrames, CSVs & Correlations
save_dir_str = str(test_dir_save)

if has_protein:
    # (A) Protein from RNA+Image
    if use_joint and ("z_ri", "protein") in preds:
        real_pro = rec_test["protein"][:, rec_test["protein_present"]]
        pred_pro = preds[("z_ri", "protein")][:, rec_test["protein_present"]]
        pro_names = np.array(stats.protein_vocab)[rec_test["protein_present"]]
        df_pred_pro = pd.DataFrame(pred_pro, columns=pro_names, index=rec_test["barcodes"])
        df_pred_pro.to_csv(save_dir_str + "/pred_pro_triomics_" + model_version + "_ri.csv")

        cor_pro_triomics = [scipy.stats.pearsonr(real_pro[:, i], pred_pro[:, i])[0] for i in range(real_pro.shape[1])]
        cor_spot_triomics = [scipy.stats.pearsonr(real_pro[i, :], pred_pro[i, :])[0] for i in range(real_pro.shape[0])]
        print("triomics cor_pro from rna+image = " + str(np.nanmean(cor_pro_triomics)))
        print("triomics cor_spot from rna+image = " + str(np.nanmean(cor_spot_triomics)))

    # (B) Protein from RNA
    real_pro = rec_test["protein"][:, rec_test["protein_present"]]
    pred_pro = preds[("z_r", "protein")][:, rec_test["protein_present"]]
    pro_names = np.array(stats.protein_vocab)[rec_test["protein_present"]]
    df_pred_pro = pd.DataFrame(pred_pro, columns=pro_names, index=rec_test["barcodes"])
    df_pred_pro.to_csv(save_dir_str + "/pred_pro_triomics_" + model_version + "_r.csv")

    cor_pro_triomics = [scipy.stats.pearsonr(real_pro[:, i], pred_pro[:, i])[0] for i in range(real_pro.shape[1])]
    cor_spot_triomics = [scipy.stats.pearsonr(real_pro[i, :], pred_pro[i, :])[0] for i in range(real_pro.shape[0])]
    print("triomics cor_pro from rna = " + str(np.nanmean(cor_pro_triomics)))
    print("triomics cor_spot from rna = " + str(np.nanmean(cor_spot_triomics)))
else:
    print("[info] No ground-truth protein data present; exporting full panel predictions without correlations.")
    all_pro_names = np.array(stats.protein_vocab)
    if use_joint and ("z_ri", "protein") in preds:
        df_pred_pro = pd.DataFrame(preds[("z_ri", "protein")], columns=all_pro_names, index=rec_test["barcodes"])
        df_pred_pro.to_csv(save_dir_str + "/pred_pro_triomics_" + model_version + "_ri.csv")

    df_pred_pro = pd.DataFrame(preds[("z_r", "protein")], columns=all_pro_names, index=rec_test["barcodes"])
    df_pred_pro.to_csv(save_dir_str + "/pred_pro_triomics_" + model_version + "_r.csv")

# (C) RNA from RNA+Image
if use_joint and ("z_ri", "rna") in preds:
    real_rna = rec_test["rna"][:, rec_test["rna_present"]]
    pred_rna = preds[("z_ri", "rna")][:, rec_test["rna_present"]]
    rna_names = np.array(stats.gene_vocab)[rec_test["rna_present"]]
    df_pred_rna = pd.DataFrame(pred_rna, columns=rna_names, index=rec_test["barcodes"])
    df_pred_rna.to_csv(save_dir_str + "/pred_rna_triomics_" + model_version + "_ri.csv")

    cor_rna_triomics = [scipy.stats.pearsonr(real_rna[:, i], pred_rna[:, i])[0] for i in range(real_rna.shape[1])]
    cor_spot_triomics = [scipy.stats.pearsonr(real_rna[i, :], pred_rna[i, :])[0] for i in range(real_rna.shape[0])]
    print("triomics cor_rna from rna+image = " + str(np.nanmean(cor_rna_triomics)))
    print("triomics cor_spot from rna+image = " + str(np.nanmean(cor_spot_triomics)))

# (D) RNA from RNA
real_rna = rec_test["rna"][:, rec_test["rna_present"]]
pred_rna = preds[("z_r", "rna")][:, rec_test["rna_present"]]
rna_names = np.array(stats.gene_vocab)[rec_test["rna_present"]]
df_pred_rna = pd.DataFrame(pred_rna, columns=rna_names, index=rec_test["barcodes"])
df_pred_rna.to_csv(save_dir_str + "/pred_rna_triomics_" + model_version + "_r.csv")

cor_rna_triomics = [scipy.stats.pearsonr(real_rna[:, i], pred_rna[:, i])[0] for i in range(real_rna.shape[1])]
cor_spot_triomics = [scipy.stats.pearsonr(real_rna[i, :], pred_rna[i, :])[0] for i in range(real_rna.shape[0])]
print("triomics cor_rna_rna from rna = " + str(np.nanmean(cor_rna_triomics)))
print("triomics cor_spot_rna from rna = " + str(np.nanmean(cor_spot_triomics)))

# 7. Package Outputs & Write to .h5ad
named_arrays = {}

for k, t in latents.items():
    named_arrays[k] = t.cpu().numpy()
for k, t in zhat.items():
    named_arrays[k] = t.cpu().numpy()

key_map = {
    "r_from_ri": ("z_ri", "rna"),
    "r_from_p": ("z_p", "rna"),
    "r_from_r": ("z_r", "rna"),
    "p_from_ri": ("z_ri", "protein"),
    "p_from_p": ("z_p", "protein"),
    "p_from_r": ("z_r", "protein"),
}

for out_key, pred_key in key_map.items():
    if pred_key in preds:
        named_arrays[out_key] = preds[pred_key]

orig_adata = ad.read_h5ad(h5_path.with_suffix(".h5ad"))

if not np.array_equal(orig_adata.obs_names.to_numpy().astype(str), rec_test["barcodes"]):
    orig_adata = orig_adata[rec_test["barcodes"]].copy()

out_h5ad_path = test_dir_save / f"triomics_{model_version}_pred.h5ad"

write_output(
    adata_in=orig_adata,
    named_arrays=named_arrays,
    out_path=out_h5ad_path,
    provenance={
        "model_version": model_version,
        "library_id": lib,
        "use_joint": use_joint,
    },
    gene_ids=list(stats.gene_vocab),
    gene_symbols=list(stats.gene_vocab),
    protein_ids=list(stats.protein_vocab),
    protein_symbols=list(stats.protein_vocab),
    rna_scale="raw_counts",
    protein_scale="raw_counts" if has_protein else "rate_mu",
)