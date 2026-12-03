# Device.
import torch


dev = "cuda" if torch.cuda.is_available() else "cpu"
