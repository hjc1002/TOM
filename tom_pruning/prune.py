import torch

from .model import capture_inputs, linear_layers
from .score import TOMStats, tom_score


@torch.no_grad()
def prune_tom(model, calibration, device, sparsity_ratio, lambda_m, sigma):
    use_cache = model.config.use_cache
    model.config.use_cache = False
    try:
        inputs, outputs, attention_mask, position_ids, position_embeddings = capture_inputs(
            model, calibration, device
        )
        nsamples = len(calibration)
        for i, block in enumerate(model.model.layers):
            layers = linear_layers(block)
            if f"model.layers.{i}" in model.hf_device_map:
                dev = model.hf_device_map[f"model.layers.{i}"]
                inputs, outputs = inputs.to(dev), outputs.to(dev)
                attention_mask = attention_mask.to(dev) if attention_mask is not None else None
                position_ids = position_ids.to(dev) if position_ids is not None else None
            block_args = {
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "position_embeddings": position_embeddings,
            }
            stats = {}
            for name, layer in layers.items():
                stats[name] = TOMStats(layer)

            def collect(name):
                def hook(_, inp, out):
                    stats[name].add_batch(inp[0].data, out.data)
                return hook

            handles = []
            try:
                for name, layer in layers.items():
                    handles.append(layer.register_forward_hook(collect(name)))
                for j in range(nsamples):
                    outputs[j] = block(inputs[j], **block_args)[0]
            finally:
                for handle in handles:
                    handle.remove()

            for name, layer in layers.items():
                weight = layer.weight.data
                scores = tom_score(weight, stats[name], nsamples, lambda_m, sigma)
                mask = torch.zeros_like(weight, dtype=torch.bool)
                sorted_scores = torch.sort(scores, dim=-1, stable=True)
                indices = sorted_scores[1][:, :int(scores.shape[1] * sparsity_ratio)]
                mask.scatter_(1, indices, True)
                weight[mask] = 0

            for j in range(nsamples):
                outputs[j] = block(inputs[j].unsqueeze(0), **block_args)[0]
            inputs, outputs = outputs, inputs
    finally:
        model.config.use_cache = use_cache
        torch.cuda.empty_cache()


def measured_sparsity(model):
    zeros = 0
    total = 0
    for block in model.model.layers:
        for layer in linear_layers(block).values():
            weight = layer.weight.data
            zeros += (weight == 0).sum().item()
            total += weight.numel()
    return zeros / total
