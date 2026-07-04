import torch
from snntorch import spikegen

def encode_to_spikes(data, num_steps=25):
    data = torch.tensor(data, dtype=torch.float32)
    return spikegen.rate(data, num_steps=num_steps)
