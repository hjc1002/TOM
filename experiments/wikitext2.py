import torch
from datasets import load_dataset


@torch.no_grad()
def wikitext2_ppl(model, tokenizer, device):
    shard = "/data/wikitext2/test.parquet"
    test = load_dataset("parquet", data_files={"test": shard}, split="test")
    tokens = tokenizer("\n\n".join(test["text"]), return_tensors="pt").input_ids
    seqlen = model.seqlen
    nblocks = tokens.numel() // seqlen
    loss_fn = torch.nn.CrossEntropyLoss()
    nlls = []
    for i in range(nblocks):
        inputs = tokens[:, i * seqlen:(i + 1) * seqlen].to(device)
        logits = model(inputs).logits[:, :-1, :].contiguous()
        labels = inputs[:, 1:]
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        nlls.append(loss.float() * seqlen)
    return torch.exp(torch.stack(nlls).sum() / (nblocks * seqlen)).item()
