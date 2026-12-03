# CLIP name and normalization constants.
import torch

CLIP_NAME = "openai/clip-vit-base-patch16"

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLIP_MEAN  = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD   = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
