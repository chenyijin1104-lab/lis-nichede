#!/usr/bin/env python3
"""Batched Multi-Context CellGemma (google/cellgemma-e4b) Dual Target-Drug Concordance Runner.
Strictly implements vcwm-virtual-cell-perturbation guardrails:
- Official Gemma 4 prompt format (<bos><|turn>user\n...<turn|>\n<|turn>model\n, add_special_tokens=False)
- Assay-matched Stage-2 ExpressionDecoder ONLY for matched datasets (hepg2/rpe1/k562/tahoe)
- Strict Stage-1 ranked +GENE/-GENE replicate-consistency voting for unmatched primary human parenchyma
- Explicit Mean-Shift baseline alongside CellGemma predictions + 10 stochastic repeats (temp=0.7)
- Resumable incremental CSV checkpointing after every perturbation!
"""
import argparse
import gc
import json
import os
import time
import numpy as np
import pandas as pd
import safetensors.torch
import torch
from torch import nn
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "/root/autodl-tmp/cellgemma_local"
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

U4_UP = {
    "ABCC1", "ANXA1", "ANXA2", "ANXA3", "ANXA5", "ATF3", "BACE2", "BIRC3", "CDCP1",
    "CLDN1", "CXCL1", "ENAH", "ETS1", "FILIP1L", "FLNA", "FOSL1", "GDF15", "HDAC7",
    "ICAM1", "IL18", "ITGA3", "ITGAV", "ITGB4", "ITGB6", "ITGB8", "ITPR3", "KLF5",
    "KRT7", "LAMC2", "MACC1", "MAP1B", "MFSD6", "MMP7", "MYOF", "PALLD", "PFKP",
    "PGM2L1", "PLK2", "PMEPA1", "RRAD", "SERPINE1", "SLC38A1", "SLCO3A1", "SLFN5",
    "SMYD2", "SOX4", "TES", "TMSB10", "TNFAIP2", "TNFAIP3", "TNFAIP8", "TNFRSF12A",
    "TPM1", "TPM4", "TRIM22", "TUBB6", "TYMP", "ZC2HC1A",
}
U4_DN = {
    "ALDH6A1", "CISH", "DCXR", "EPHX1", "EPHX2", "FBP1", "FMO5", "GADD45G", "IL6R",
    "KIF22", "PEBP1", "SELENBP1", "SELENOP", "SOCS2", "TENT5C", "TST",
}
CC = {"MKI67", "TOP2A", "CDK1", "CCNB1", "PCNA", "BIRC5", "UBE2C", "NUSAP1", "AURKB"}
ISR = {"DDIT3", "ATF4", "CHAC1", "TRIB3", "ASNS", "HSPA5"}
AP1 = {"FOS", "FOSB", "FOSL1", "FOSL2", "JUN", "JUNB", "JUND", "ATF3"}
ESCRT = {"CHMP6", "UBAP1", "VPS28", "TSG101", "CHMP3", "VPS37A"}


class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_hf_json(filename: str):
    with open(os.path.join(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)


def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(pert_txt: str, genes: list[str], ctrl_expr: np.ndarray, baseline: np.ndarray) -> str:
    return (
        f"{PREAMBLE}\n\n{pert_txt}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )


def parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]
    down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]
    return up, down


def load_context(ctx_name: str, primary_baselines: dict, controls_all: dict):
    """Return (genes, ctrl_expr, mean_vec, decoder_or_None, stage1_only)."""
    if ctx_name in controls_all:
        cfg = load_hf_json(f"decoders/{ctx_name}/config.json")
        dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"]).eval()
        dec.load_state_dict(safetensors.torch.load_file(os.path.join(MODEL_ID, f"decoders/{ctx_name}/model.safetensors")))
        md = {k.upper(): float(v) for k, v in load_hf_json(f"decoders/{ctx_name}/mean_delta_global.json").items()}
        ctrl_obj = controls_all[ctx_name]
        genes = [g.upper() for g in ctrl_obj["genes"]]
        cells = ctrl_obj["cells"]
        ctrl_expr = np.mean([np.array(c["expression"], dtype=np.float32) for c in cells], axis=0).astype(np.float32)
        mean_vec = np.array([md.get(g, 0.0) for g in genes], dtype=np.float32)
        return genes, ctrl_expr, mean_vec, dec, False
    # Unmatched primary human visceral parenchyma -> strict stage1-only (Guardrail #1)!
    ref_ds = "tahoe"
    ctrl_obj = controls_all[ref_ds]
    genes = [g.upper() for g in ctrl_obj["genes"]]
    md = {k.upper(): float(v) for k, v in load_hf_json(f"decoders/{ref_ds}/mean_delta_global.json").items()}
    expr_map = primary_baselines[ctx_name]
    ctrl_expr = np.array([float(expr_map.get(g, 0.0)) for g in genes], dtype=np.float32)
    # Normalize primary log1p expression to comparable scale if needed (preserve exact top-1000 rank order)
    mean_vec = np.array([md.get(g, 0.0) for g in genes], dtype=np.float32)
    return genes, ctrl_expr, mean_vec, None, True


def score_module(vec: np.ndarray, gene_to_idx: dict[str, int], gset: set[str]) -> float:
    idxs = [gene_to_idx[g] for g in gset if g in gene_to_idx]
    return float(np.mean(vec[idxs])) if idxs else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gene_kd", "drug"], required=True)
    ap.add_argument("--contexts", required=True, help="Comma-separated context names")
    ap.add_argument("--panel-json", required=True)
    ap.add_argument("--baselines-json", required=True)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.panel_json, encoding="utf-8") as f:
        panel = json.load(f)
    with open(args.baselines_json, encoding="utf-8") as f:
        primary_baselines = json.load(f)

    done_keys = set()
    if os.path.exists(args.out_csv) and os.path.getsize(args.out_csv) > 50:
        prev = pd.read_csv(args.out_csv)
        done_keys = set(zip(prev["context"], prev["perturbation"]))
        print(f"[RESUME] {len(done_keys)} context-perturbations already done", flush=True)

    print(f"[LOAD] Downloading/loading {MODEL_ID} metadata & weights on RTX 5090...", flush=True)
    t0 = time.time()
    controls_all = load_hf_json("controls_sample.json")
    kg = load_hf_json("kg_sentences.json") if args.mode == "gene_kd" else None
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        dtype=torch.bfloat16,
        local_files_only=True,
        use_kernels=False,
        attn_implementation="sdpa",
    ).eval()
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    print(f"[READY] Model loaded in {time.time()-t0:.1f}s | device={model.device}", flush=True)

    contexts = [c.strip() for c in args.contexts.split(",") if c.strip()]
    total_jobs = len(contexts) * len(panel)
    job_i = 0

    for ctx in contexts:
        genes, ctrl_expr, mean_vec, decoder, stage1_only = load_context(ctx, primary_baselines, controls_all)
        gene_to_idx = {g: i for i, g in enumerate(genes)}
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        ms_lfc = baseline - ctrl_expr
        ms_up = score_module(ms_lfc, gene_to_idx, U4_UP)
        ms_dn = score_module(ms_lfc, gene_to_idx, U4_DN)
        up_idxs = [gene_to_idx[g] for g in U4_UP if g in gene_to_idx]
        dn_idxs = [gene_to_idx[g] for g in U4_DN if g in gene_to_idx]

        for item in panel:
            job_i += 1
            pname = item["gene"] if args.mode == "gene_kd" else item["drug_name"]
            if (ctx, pname) in done_keys:
                continue
            if args.mode == "gene_kd":
                sent = kg.get(pname.upper(), "").strip()
                if not sent:
                    print(f"  [SKIP] {pname} not in kg_sentences.json", flush=True)
                    continue
                pert_txt = f"Gene knockdown: {sent}"
                cat = item.get("category", "")
            else:
                pert_txt = f"Drug name: {item['drug_name']}\nDrug SMILES: {item['smiles']}\nConcentration: {item['conc']}"
                cat = item.get("category", "")

            prompt = build_prompt(pert_txt, genes, ctrl_expr, baseline)
            wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
            inp = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False).to(model.device)
            in_len = inp["input_ids"].shape[1]

            t_p = time.time()
            lfc_runs = []
            net_vote_runs = []
            up_votes = np.zeros(len(genes), dtype=np.int32)
            dn_votes = np.zeros(len(genes), dtype=np.int32)
            rem = args.repeats
            while rem > 0:
                bs = min(args.batch_size, rem)
                b_ids = inp["input_ids"].expand(bs, -1)
                b_mask = inp["attention_mask"].expand(bs, -1)
                with torch.no_grad():
                    out_ids = model.generate(
                        input_ids=b_ids, attention_mask=b_mask,
                        max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.7,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=[tokenizer.eos_token_id, eot_id],
                    )
                for b in range(bs):
                    text = tokenizer.decode(out_ids[b, in_len:], skip_special_tokens=True).strip()
                    up_g, dn_g = parse_genes(text, gene_to_idx)
                    # Ranked signed score vector (+1/(rank+1) or simple +1/-1 vote per repeat)
                    v_run = np.zeros(len(genes), dtype=np.float32)
                    for g in set(up_g):
                        up_votes[gene_to_idx[g]] += 1
                        v_run[gene_to_idx[g]] = 1.0
                    for g in set(dn_g):
                        dn_votes[gene_to_idx[g]] += 1
                        v_run[gene_to_idx[g]] = -1.0
                    net_vote_runs.append(v_run)
                    res_vec = np.zeros_like(baseline)
                    if (not stage1_only) and decoder is not None and (up_g or dn_g):
                        task_oh = [0.0] * 7 + [1.0]
                        feats, cvals, idxs = [], [], []
                        for is_up, glist in ((1.0, up_g), (0.0, dn_g)):
                            for rk, g in enumerate(glist):
                                gi = gene_to_idx[g]
                                feats.append([is_up, float(rk), float(len(up_g)), float(len(dn_g))] + task_oh)
                                cvals.append(float(baseline[gi]))
                                idxs.append(gi)
                        with torch.no_grad():
                            deltas = decoder(torch.tensor(feats, dtype=torch.float32), torch.tensor(cvals, dtype=torch.float32))
                        res_vec[idxs] = deltas.cpu().numpy().flatten()
                    lfc_runs.append((baseline + res_vec) - ctrl_expr)
                rem -= bs
                del out_ids

            # Stage-1 replicate-consistency metrics (valid for BOTH matched & primary tissues!)
            vote_mat = np.vstack(net_vote_runs)  # (repeats, n_genes)
            run_up_vote = vote_mat[:, up_idxs].mean(axis=1)
            run_dn_vote = vote_mat[:, dn_idxs].mean(axis=1)
            run_attr_vote = run_up_vote - run_dn_vote
            vote_attr_mean = float(run_attr_vote.mean())
            vote_attr_sd = float(run_attr_vote.std(ddof=1)) if args.repeats > 1 else 0.0
            vote_attr_z = vote_attr_mean / vote_attr_sd if vote_attr_sd > 1e-8 else 0.0
            mean_vote_vec = vote_mat.mean(axis=0)

            rec = {
                "mode": args.mode, "context": ctx, "stage1_only": stage1_only,
                "perturbation": pname, "category": cat, "repeats": args.repeats,
                "n_up_genes": len(up_idxs), "n_dn_genes": len(dn_idxs),
                "vote_up_mean": float(run_up_vote.mean()),
                "vote_dn_mean": float(run_dn_vote.mean()),
                "vote_attr_mean": vote_attr_mean, "vote_attr_sd": vote_attr_sd, "vote_attr_z": vote_attr_z,
                "vote_ap1": score_module(mean_vote_vec, gene_to_idx, AP1),
                "vote_cc": score_module(mean_vote_vec, gene_to_idx, CC),
                "vote_isr": score_module(mean_vote_vec, gene_to_idx, ISR),
                "vote_escrt": score_module(mean_vote_vec, gene_to_idx, ESCRT),
                "ms_up_lfc": ms_up, "ms_dn_lfc": ms_dn, "ms_attr_lfc": ms_up - ms_dn,
            }
            if not stage1_only:
                lfc_mat = np.vstack(lfc_runs)
                r_up = lfc_mat[:, up_idxs].mean(axis=1)
                r_dn = lfc_mat[:, dn_idxs].mean(axis=1)
                r_at = r_up - r_dn
                mean_lfc = lfc_mat.mean(axis=0)
                sd_at = float(r_at.std(ddof=1)) if args.repeats > 1 else 0.0
                rec.update({
                    "pred_up_lfc": float(r_up.mean()),
                    "pred_dn_lfc": float(r_dn.mean()),
                    "pred_attr_lfc": float(r_at.mean()),
                    "pred_attr_z": float(r_at.mean() / sd_at) if sd_at > 1e-8 else 0.0,
                    "resid_over_ms_attr": float(r_at.mean() - (ms_up - ms_dn)),
                    "pred_ap1_lfc": score_module(mean_lfc, gene_to_idx, AP1),
                    "pred_cc_lfc": score_module(mean_lfc, gene_to_idx, CC),
                    "pred_isr_lfc": score_module(mean_lfc, gene_to_idx, ISR),
                })
            else:
                for k in ["pred_up_lfc", "pred_dn_lfc", "pred_attr_lfc", "pred_attr_z", "resid_over_ms_attr", "pred_ap1_lfc", "pred_cc_lfc", "pred_isr_lfc"]:
                    rec[k] = np.nan

            # Key individual hallmark vote balances
            for kg_name in ["ITGB6", "ITGAV", "LAMC2", "SOX4", "KRT7", "MMP7", "GDF15", "FOSL1", "SERPINE1"]:
                gi = gene_to_idx.get(kg_name)
                rec[f"v_{kg_name}"] = float(mean_vote_vec[gi]) if gi is not None else np.nan

            df_one = pd.DataFrame([rec])
            write_hdr = not os.path.exists(args.out_csv) or os.path.getsize(args.out_csv) == 0
            df_one.to_csv(args.out_csv, mode="a", header=write_hdr, index=False)
            print(f"  [{job_i}/{total_jobs}] {ctx:18s} | {pname:15s} | vote_attr={vote_attr_mean:+.4f} (Z={vote_attr_z:+.2f}) | pred_attr={rec['pred_attr_lfc']:+.4f} | {time.time()-t_p:.1f}s", flush=True)
            torch.cuda.empty_cache()
        gc.collect()
    print(f"[ALL DONE] {args.mode} saved -> {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
