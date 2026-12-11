import json
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "/data/models/llama-3.2-1b"


def load_llama(model_path=None):
    checkpoint = MODEL_ID
    if model_path is not None:
        checkpoint = Path(model_path)
        config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        architecture = config.get("model_type"), config.get("hidden_size"), config.get("num_hidden_layers")
        if architecture != ("llama", 2048, 16):
            raise ValueError("Expected a local checkpoint.")

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, torch_dtype=torch.float16, cache_dir="llm_weights",
        low_cpu_mem_usage=True, device_map="auto",
    )
    model.seqlen = min(model.config.max_position_embeddings, 4096)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=False)
    device = model.hf_device_map.get("lm_head", model.hf_device_map.get("", "cuda:0"))
    return model, tokenizer, device


def linear_layers(module, name=""):
    if type(module) is nn.Linear:
        return {name: module}
    layers = {}
    for child_name, child in module.named_children():
        path = name + "." + child_name if name else child_name
        layers.update(linear_layers(child, path))
    return layers


def capture_inputs(model, samples, device):
    blocks = model.model.layers
    device = model.hf_device_map.get("model.embed_tokens", device)
    dtype = next(model.parameters()).dtype
    inputs = torch.zeros((len(samples), model.seqlen, model.config.hidden_size), dtype=dtype, device=device)
    cache = {"index": 0, "attention_mask": None, "position_ids": None, "position_embeddings": None}

    class InputCaptured(Exception):
        pass

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            if hasattr(module, "layer_type"):
                self.layer_type = module.layer_type

        def forward(self, hidden_states, **kwargs):
            inputs[cache["index"]] = hidden_states
            cache["index"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            cache["position_ids"] = kwargs.get("position_ids")
            cache["position_embeddings"] = kwargs.get("position_embeddings")
            raise InputCaptured

    first_block = blocks[0]
    blocks[0] = Catcher(first_block)
    try:
        for sample in samples:
            try:
                model(sample.to(device))
            except InputCaptured:
                pass
    finally:
        blocks[0] = first_block
    return (
        inputs, torch.zeros_like(inputs), cache["attention_mask"],
        cache["position_ids"], cache["position_embeddings"],
    )
