import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch

def softmax(logits):
    exp = torch.exp(logits - logits.max(dim=-1, keepdim=True).values)
    return exp / exp.sum(dim=-1, keepdim=True)

logits = torch.tensor([2.0, 1.0, 0.1])
probs = softmax(logits)
print(f"Logits: {logits}")
print(f"Probabilities: {probs}")
print(f"Sum: {probs.sum():.4f}")

print(torch.cuda.is_available()); 
print(torch.cuda.get_device_name(0))

