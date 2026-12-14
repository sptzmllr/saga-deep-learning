# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 J. Spitzmueller

# Model part of the PV segmentation tool.
# Appended to DL_Protocol_Script (dl_protocol.py).
#
# Kleebauer et al. (2023): a torchvision DeepLabV3 with a
# ResNet-101 backbone and one output channel, trained on
# drone, aerial and satellite imagery of 0.1 to 3.2 m.
# As in the authors' notebooks: RGB / 255 (no further
# normalisation), 256 x 256 cells, sigmoid >= 0.5.
#
# The checkpoint is a whole pickled model (torch.save(
# model)), not a state dict. It is loaded with the safe
# loader all the same, allowing exactly the torch and
# torchvision classes such a model consists of; any other
# class in the file stops the tool. The tensors are then
# copied into a freshly built model.
#
# Windows overlap, their probabilities are blended with
# weights falling off towards the window edges.

_PV_ALLOWED = [
    "torchvision.models.segmentation.deeplabv3.DeepLabV3",
    "torchvision.models.segmentation.deeplabv3.DeepLabHead",
    "torchvision.models.segmentation.deeplabv3.ASPP",
    "torchvision.models.segmentation.deeplabv3.ASPPConv",
    "torchvision.models.segmentation.deeplabv3.ASPPPooling",
    "torchvision.models.segmentation.fcn.FCNHead",
    "torchvision.models._utils.IntermediateLayerGetter",
    "torchvision.models.resnet.ResNet",
    "torchvision.models.resnet.Bottleneck",
    "torch.nn.modules.conv.Conv2d",
    "torch.nn.modules.batchnorm.BatchNorm2d",
    "torch.nn.modules.activation.ReLU",
    "torch.nn.modules.pooling.MaxPool2d",
    "torch.nn.modules.pooling.AdaptiveAvgPool2d",
    "torch.nn.modules.container.Sequential",
    "torch.nn.modules.container.ModuleList",
    "torch.nn.modules.dropout.Dropout",
    "collections.OrderedDict",
    "builtins.set",
]

def _pv_resolve(name):
    import importlib
    module, _, attr = name.rpartition(".")
    return getattr(importlib.import_module(module), attr)

def _pv_tensors(module, prefix=""):
    # parameters and persistent buffers of an unpickled module, without
    # calling its methods (the object comes from an older torch version)
    out = {}
    skip = getattr(module, "_non_persistent_buffers_set", set())
    for k, v in (getattr(module, "_parameters", None) or {}).items():
        if v is not None:
            out[prefix + k] = v
    for k, v in (getattr(module, "_buffers", None) or {}).items():
        if v is not None and k not in skip:
            out[prefix + k] = v
    for k, m in (getattr(module, "_modules", None) or {}).items():
        if m is not None:
            out.update(_pv_tensors(m, prefix + k + "."))
    return out

def _pv_model(params, torch, torchvision):
    path = resource(params, "weights")

    # the classes the file needs: all must be on the list
    list_globals = getattr(torch.serialization, "get_unsafe_globals_in_checkpoint", None)
    needed = list_globals(path) if list_globals else _PV_ALLOWED
    unknown = [n for n in needed if n not in _PV_ALLOWED]
    if unknown:
        raise RuntimeError("the checkpoint contains classes that are not expected in a DeepLabV3 model: %s"
                           % ", ".join(unknown))
    allowed = []
    for name in needed:
        try:
            allowed.append(_pv_resolve(name))
        except (ImportError, AttributeError) as e:
            raise RuntimeError("class %s of the checkpoint not found in this torchvision (%s)" % (name, e))

    with torch.serialization.safe_globals(allowed):
        obj = torch.load(path, map_location="cpu", weights_only=True)

    state = _pv_tensors(obj) if hasattr(obj, "_modules") else dict(obj)
    state = {k: v for k, v in state.items() if not k.startswith("aux_classifier.")}   # training only

    model = torchvision.models.segmentation.deeplabv3_resnet101(
        weights=None, weights_backbone=None, num_classes=1, aux_loss=False)
    model.load_state_dict(state, strict=True)
    log("%s: %d tensors" % (os.path.basename(path), len(state)))
    return model.eval()

def _pv_windows(n, size, step):
    # window origins along one axis, the last one aligned to the end
    if n <= size:
        return [0]
    origins = list(range(0, n - size, step))
    origins.append(n - size)
    return origins

def _pv_weights(size, ramp, np):
    # 2-D blending weights: 1 inside, falling linearly to the edges over 'ramp' cells
    w = np.ones(size, np.float32)
    if ramp > 0:
        r = (np.arange(ramp, dtype=np.float32) + 1) / (ramp + 1)
        w[:ramp] = r
        w[-ramp:] = r[::-1]
    return np.outer(w, w)

def predict(data, params):
    import numpy as np

    if data.shape[0] != 3:
        raise RuntimeError("the PV model needs red, green and blue, got %d bands" % data.shape[0])

    nrows, ncols = data.shape[1], data.shape[2]
    valid = ~np.isnan(data).any(axis=0)
    if not valid.any():
        raise RuntimeError("all input cells are NoData")

    #-----------------------------------------------------
    # 8 bit as is, or a given range stretched to 0..255; then / 255
    lo, hi = params.get("min"), params.get("max")
    if lo is not None and hi is not None and float(hi) > float(lo):
        data -= float(lo)
        data *= 255.0 / (float(hi) - float(lo))
    np.clip(data, 0, 255, out=data)
    data /= 255.0
    np.nan_to_num(data, copy=False, nan=0.0)

    #-----------------------------------------------------
    import torch
    import torchvision

    device = params.get("device")
    if not device:
        mps = getattr(torch.backends, "mps", None)
        device = "cuda" if torch.cuda.is_available() else "mps" if mps and mps.is_available() else "cpu"

    model = _pv_model(params, torch, torchvision).to(device)
    log("torch %s, torchvision %s, device %s" % (torch.__version__, torchvision.__version__, device))

    size = int(params.get("patch_size") or 256)
    overlap = min(0.5, max(0.0, float(params.get("patch_overlap") or 0.25)))
    step = max(1, int(round(size * (1.0 - overlap))))
    batch = max(1, int(params.get("batch_size") or 8))

    # small grids: pad to one window (reflect, so the borders look like image)
    pad_r, pad_c = max(0, size - nrows), max(0, size - ncols)
    if pad_r or pad_c:
        data = np.pad(data, ((0, 0), (0, pad_r), (0, pad_c)), mode="reflect" if min(nrows, ncols) > 1 else "edge")
    rows, cols = data.shape[1], data.shape[2]

    weights = _pv_weights(size, (size - step) if overlap > 0 else 0, np)
    prob = np.zeros((rows, cols), np.float32)
    wsum = np.zeros((rows, cols), np.float32)

    windows = [(y, x) for y in _pv_windows(rows, size, step) for x in _pv_windows(cols, size, step)
               if valid[y:y + size, x:x + size].any()]
    log("%d windows of %d x %d cells, overlap %d %%" % (len(windows), size, size, round(overlap * 100)))

    with torch.inference_mode():
        for i in range(0, len(windows), batch):
            chunk = windows[i:i + batch]
            x = torch.from_numpy(np.stack([data[:, y:y + size, x0:x0 + size] for y, x0 in chunk])).to(device)
            out = torch.sigmoid(model(x)["out"][:, 0]).float().cpu().numpy()
            for (y, x0), p in zip(chunk, out):
                prob[y:y + size, x0:x0 + size] += p * weights
                wsum[y:y + size, x0:x0 + size] += weights
            progress(5 + 90 * min(len(windows), i + batch) / max(1, len(windows)))

    prob = prob[:nrows, :ncols]
    wsum = wsum[:nrows, :ncols]
    with np.errstate(invalid="ignore", divide="ignore"):
        prob /= wsum
    prob[~valid | (wsum <= 0)] = np.nan

    threshold = float(params.get("threshold") if params.get("threshold") is not None else 0.5)
    mask = np.where(np.isnan(prob), np.nan, (prob >= threshold).astype(np.float32))

    n = int(np.nansum(mask))
    log("PV cells: %d (%.2f %% of the valid cells)" % (n, 100.0 * n / max(1, int(valid.sum()))))

    if params.get("probability"):
        return np.stack([mask, prob]).astype(np.float32), ["PV Systems", "PV Probability"], float("nan")
    return mask[None].astype(np.float32), ["PV Systems"], float("nan")

run(predict)
