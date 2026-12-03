# CLIP classifier: scaled cosine between image features and prompt text features.
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer

from clip_model import CLIP_NAME, IMNET_MEAN, IMNET_STD, CLIP_MEAN, CLIP_STD

PROMPT = "a photo of a {}"


class CLIPAdapt(nn.Module):

    def __init__(self, classnames, prompt=PROMPT):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(CLIP_NAME).eval().requires_grad_(False)
        tok = CLIPTokenizer.from_pretrained(CLIP_NAME)
        prompts = [prompt.format(c.replace("_", " ")) for c in classnames]
        t = tok(prompts, padding=True, return_tensors="pt")

        self.register_buffer("input_ids", t["input_ids"])
        self.register_buffer("attention_mask", t["attention_mask"])
        self.scale = self.clip.logit_scale.exp().item()
        for n, v in [("im_mean", IMNET_MEAN), ("im_std", IMNET_STD),
                     ("clip_mean", CLIP_MEAN), ("clip_std", CLIP_STD)]:
            self.register_buffer(n, v)


    def image_features(self, x, normalize=True):
        x = (x * self.im_std + self.im_mean - self.clip_mean) / self.clip_std
        f = self.clip.visual_projection(self.clip.vision_model(pixel_values=x).pooler_output)
        return F.normalize(f, dim=1) if normalize else f


    def text_features(self, classes=None):
        ids, mask = (self.input_ids, self.attention_mask) if classes is None else (self.input_ids[classes], self.attention_mask[classes])
        out = self.clip.text_model(input_ids=ids, attention_mask=mask)
        return F.normalize(self.clip.text_projection(out.pooler_output), dim=1)


    def logits_from_features(self, z, t):
        return self.scale * z @ t.T

    def forward(self, x):
        return self.logits_from_features(self.image_features(x), self.text_features())


@torch.no_grad()
def evaluate(model, loader, dev):

    model.eval()
    t = model.text_features()
    correct = total = 0
    for x, y in loader:
        pred = model.logits_from_features(model.image_features(x.to(dev)), t).argmax(1).cpu()
        correct += (pred == y).sum().item(); total += len(y)
    return correct / total
