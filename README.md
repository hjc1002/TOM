# TOM-Pruning: Target-aware Output Manifold for LLM Pruning

Junchen Hao, Weikang Meng, Yingjian Li and Zheng Zhang  
NeurIPS 2026

## Abstract

Post-training pruning compresses pretrained large language models (LLMs) by removing redundant weights without full retraining. However, existing pruning criteria mainly rely on parameter statistics or generic reconstruction errors, with limited characterization of the local geometry of pruning-induced output perturbations. In this paper, we rethink LLM pruning from a local manifold perspective and reveal that representative methods (e.g., SparseGPT and Wanda) implicitly assume an isotropic Euclidean output metric, which treats equally sized perturbations uniformly across directions and thus overlooks target-dependent sensitivity. To overcome this structural limitation, we propose Target-Aware Output Manifold Pruning (TOM-Pruning), which equips the output perturbation space with a target-aware local Riemannian metric, assigning direction-dependent geometric costs based on the perturbation's alignment with the target response. By mathematically pulling this metric back to the parameter space, we derive a basic pruning sensitivity score that inherently captures a cosine-based input-output channel affinity. To resolve the limited discriminability of this raw affinity in high-dimensional spaces, we further introduce a Competitive-Hubness Channel Affinity Mechanism to reconstruct a highly distinguishable final pruning criterion. Extensive experiments across multiple LLM families and model scales demonstrate that our manifold-driven approach generally outperforms existing no-weight-update pruning baselines under various sparsity levels and pruning patterns.

## Method

![TOM-Pruning framework showing the target-aware metric and competitive-hubness channel affinity](figures/overview.png)

**Figure 1.** Overall framework of TOM-Pruning. Stage A derives the basic TOM-Pruning with the cosine-based channel affinity by pulling a target-aware local Riemannian metric from the output perturbation space to the parameter perturbation space. Stage B reconstructs $\cos^2\theta_{i,j}$ into $\mathcal{A}_{i,j}$ through the Competitive-Hubness Channel Affinity Mechanism for the final pruning criterion.

## Repository Structure

```text
.
├── scripts_prune_advanced/
│   └── run_all_ours.sh
├── run.py
├── tom_pruning/
│   ├── model.py
│   ├── score.py
│   └── prune.py
├── experiments/
│   ├── calibration.py
│   └── wikitext2.py
├── figures/
│   └── overview.png
├── requirements.txt
├── README.md
└── LICENSE
```

The launcher calls `run.py` once. Model loading and first-block input capture are in `tom_pruning/model.py`. The two experiment modules contain the full C4 sampling and WikiText-2 evaluation procedures. [Entry point](run.py) · [Model loading](tom_pruning/model.py) · [C4 sampling](experiments/calibration.py) · [WikiText-2 PPL](experiments/wikitext2.py)

## Installation

On a machine with CUDA and Python 3.11, run the following commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Model Preparation

The default checkpoint is `NousResearch/Llama-3.2-1B`. The first run caches its weights in `llm_weights/` and loads the model in FP16. The tokenizer uses the Hugging Face cache. To use a local copy, append `--model-path /path/to/Llama-3.2-1B` to the command below. [Model card](https://huggingface.co/NousResearch/Llama-3.2-1B)

## Quick Start

The default experiment prunes LLaMA-3.2-1B with a target sparsity of 70%.

```bash
bash scripts_prune_advanced/run_all_ours.sh
```

| Model        | Mask         | Target sparsity | Calibration                      | Evaluation          |
| ------------ | ------------ | --------------- | -------------------------------- | ------------------- |
| LLaMA-3.2-1B | unstructured | 70%             | 128 C4 sequences of 4,096 tokens | WikiText-2 test PPL |

## Dataset Support

| Dataset                                                           | Split and processing                                             |
| ----------------------------------------------------------------- | ---------------------------------------------------------------- |
| [C4](https://huggingface.co/datasets/allenai/c4)                  | We sample calibration sequences from the English training shard. |
| [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) | We measure perplexity on the `wikitext-2-raw-v1` test split.     |

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{hao2026tompruning,
  title     = {{TOM-Pruning}: Target-aware Output Manifold for {LLM} Pruning},
  author    = {Junchen Hao and Weikang Meng and Yingjian Li and Zheng Zhang},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## License

This project is released under the MIT License.
