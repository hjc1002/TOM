import argparse
import csv
import fcntl
import math
from pathlib import Path


SPARSITY = 0.7
NSAMPLES = 128
SEED = 0


def save_result(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8", newline="") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0, 2)
        writer = csv.DictWriter(stream, fieldnames=list(row), delimiter="\t", lineterminator="\n")
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Prune LLM and evaluate WikiText-2 perplexity.")
    parser.add_argument("--lambda_m", type=float, help="Target-aware modulation.")
    parser.add_argument("--sigma", type=float, help="Channel affinity kernel.")
    parser.add_argument("--model-path", type=Path, help="Local copy of the base checkpoint.")
    parser.add_argument("--output", type=Path, default=Path("results/ppl.tsv"))
    args = parser.parse_args()

    import numpy as np
    import torch

    from experiments.calibration import sample_c4
    from experiments.wikitext2 import wikitext2_ppl
    from tom_pruning.model import MODEL_ID, load_llama
    from tom_pruning.prune import measured_sparsity, prune_tom

    np.random.seed(SEED)
    torch.random.manual_seed(SEED)
    model, tokenizer, device = load_llama(args.model_path)
    calibration = sample_c4(tokenizer, NSAMPLES, model.seqlen, SEED)
    prune_tom(model, calibration, device, SPARSITY, args.lambda_m, args.sigma)
    actual_sparsity = measured_sparsity(model)
    ppl = wikitext2_ppl(model, tokenizer, device)
    save_result(args.output, {
        "model": str(args.model_path or MODEL_ID),
        "method": "TOM-Pruning",
        "dataset": "wikitext2",
        "sparsity_type": "unstructured",
        "target_sparsity": f"{SPARSITY:.4f}",
        "actual_sparsity": f"{actual_sparsity:.4f}",
        "lambda_m": args.lambda_m,
        "sigma": args.sigma,
        "nsamples": NSAMPLES,
        "seed": SEED,
        "seqlen": model.seqlen,
        "ppl": f"{ppl:.4f}",
    })


if __name__ == "__main__":
    main()
