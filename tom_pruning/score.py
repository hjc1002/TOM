import torch
import torch.nn as nn


torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class TOMStats:
    def __init__(self, layer):
        self.layer = layer
        rows, columns = layer.weight.shape
        device = layer.weight.device
        self.nsamples = 0
        self.input_energy = torch.zeros(columns, device=device)
        self.output_energy = torch.zeros(rows, device=device)
        self.ytx_sum = torch.zeros((rows, columns), device=device, dtype=torch.float32)

    def add_batch(self, inp, out):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        if len(out.shape) == 2:
            out = out.unsqueeze(0)
        batch_size = inp.shape[0]

        if isinstance(self.layer, nn.Linear):
            if len(inp.shape) == 3:
                inp = inp.reshape(-1, inp.shape[-1])
                out = out.reshape(-1, out.shape[-1])
            inp = inp.t()
            out = out.t()

        self.input_energy *= self.nsamples / (self.nsamples + batch_size)
        self.nsamples += batch_size
        inp_float = inp.to(torch.float32)
        out_float = out.to(torch.float32)
        self.input_energy += torch.norm(inp_float, p=2, dim=1) ** 2 / self.nsamples
        self.output_energy += torch.norm(out_float, p=2, dim=1) ** 2
        self.ytx_sum += out_float @ inp_float.t()


def tom_score(weight, stats, nsamples, lambda_m, sigma):
    weight_abs = weight.abs().float()
    x_norm = torch.sqrt(torch.clamp(stats.input_energy, min=0))
    y_norm = torch.sqrt(torch.clamp(stats.output_energy, min=0))
    weight_input_term = weight_abs * x_norm.reshape((1, -1))

    projection = stats.ytx_sum / nsamples
    y_norm_for_cosine = y_norm / (nsamples ** 0.5)
    denom = y_norm_for_cosine.unsqueeze(1) * x_norm.unsqueeze(0)
    cosine = torch.where(denom > 0, projection.abs() / denom, 0.0)
    cosine = torch.clamp(cosine, 0.0, 1.0)
    affinity = torch.exp(-(1 - cosine) ** 2 / (2 * sigma ** 2))
    kernel_sum = affinity.sum(dim=1, keepdim=True)
    routing_share = affinity / (kernel_sum + 1e-6)
    competitive_kernel = affinity * routing_share

    local_energy = (y_norm.unsqueeze(1) ** 2) * competitive_kernel
    raw_hubness = local_energy.sum(dim=0)
    smoothed_hubness = torch.log1p(raw_hubness)
    hubness = smoothed_hubness / (smoothed_hubness.mean() + 1e-6)
    interaction = lambda_m * local_energy * hubness.unsqueeze(0)
    return weight_input_term.square() + weight_input_term.square() * interaction