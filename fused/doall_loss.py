# Helpers for intermediate image features and MMD (not used with the default arguments).
import torch
import torch.nn.functional as F


def image_features_with_layers(model, x, layers):


    enc_layers = model.clip.vision_model.encoder.layers
    cache, hooks = {}, []
    for i in layers:
        def hook(module, inputs, output, i=i):
            h = output[0] if isinstance(output, tuple) else output
            cache[i] = h[:, 0]
        hooks.append(enc_layers[i].register_forward_hook(hook))
    try:
        f = model.image_features(x, normalize=False)
    finally:
        for h in hooks:
            h.remove()
    return f, [cache[i] for i in layers]


def parse_layers(spec, model):

    n = len(model.clip.vision_model.encoder.layers)
    return list(range(n)) if spec == "all" else [int(s) for s in spec.split(",")]


def direct_replay_loss(logits_a, s_a, beta_s=1.0):

    log_p = F.log_softmax(logits_a / beta_s, dim=1)
    log_q = F.log_softmax(s_a / beta_s, dim=1)
    return beta_s ** 2 * (log_p.exp() * (log_p - log_q)).sum(1).mean()


def mmd_rbf(a, b):

    xy = torch.cat([a, b])
    sq = (xy * xy).sum(1)
    d2 = (sq[:, None] + sq[None, :] - 2 * xy @ xy.T).clamp_min(0)
    with torch.no_grad():
        med = d2[d2 > 0].median() if (d2 > 0).any() else d2.new_tensor(1.0)
    K = torch.exp(-d2 / med.clamp_min(1e-12))
    n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()


def doall_terms(model, x_t, x_a, s_a, t_feats, layers, beta_s=1.0, lam_mmd=10.0):


    f_t, hs_t = image_features_with_layers(model, x_t, layers)
    f_a, hs_a = image_features_with_layers(model, x_a, layers)
    logits_a = model.logits_from_features(F.normalize(f_a, dim=1), t_feats)
    l_dir = direct_replay_loss(logits_a, s_a, beta_s)
    l_mmd = sum(mmd_rbf(ht, ha) for ht, ha in zip(hs_t, hs_a))
    return {"anc": l_dir + lam_mmd * l_mmd, "dir": l_dir, "mmd": l_mmd,
            "f_t": f_t, "f_a": f_a}
