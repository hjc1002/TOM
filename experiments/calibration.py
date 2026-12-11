import random

from datasets import load_dataset


def sample_c4(tokenizer, nsamples, seqlen, seed):
    shard = "/data/c4/c4-train.00000.json.gz"
    train = load_dataset("json", data_files={"train": shard}, split="train")
    random.seed(seed)
    samples = []
    for _ in range(nsamples):
        while True:
            index = random.randint(0, len(train) - 1)
            tokens = tokenizer(train[index]["text"], return_tensors="pt").input_ids
            if tokens.shape[1] > seqlen:
                break
        start = random.randint(0, tokens.shape[1] - seqlen - 1)
        samples.append(tokens[:, start:start + seqlen])
    return samples
