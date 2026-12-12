# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 J. Spitzmueller

# Model part of the High Resolution Canopy Height tool.
# Appended to DL_Protocol_Script (dl_protocol.py).
#
# Meta's canopy height model (Tolan et al. 2024,
# github.com/facebookresearch/HighResCanopyHeight,
# Apache-2.0): DINOv2 ViT-Huge backbone, trained on
# Maxar satellite RGB, with a DPT decoder trained on
# aerial lidar canopy heights. The model code
# (models/backbone.py, dpt_head.py, regressor.py) and
# the checkpoints are resources of canopy_height.json.
#
# As in the reference inference.py: RGB / 255, for
# aerial imagery a colour normalization towards Maxar
# intensities, standardization, 256 x 256 tiles, output
# times 10 = metres. Different from the reference, the
# aerial normalization is one linear stretch for the
# whole grid (input percentiles of the grid, target
# percentiles = median of the quantile network over
# the tiles) instead of one per tile, to avoid seams.

_CH_MEAN = [0.420, 0.411, 0.296]   # inference.py, main()
_CH_STD  = [0.213, 0.156, 0.143]
_CH_TILE = 256

_CH_CHECKPOINTS = {   # model: (resource, ViT-Huge, quantized)
    "satellite"     : ("compressed_huge"       , True, True ),
    "aerial"        : ("compressed_huge_aerial", True, True ),
    "satellite_full": ("huge_satellite"        , True, False),
}

def _ch_modules(params):
    # the model code expects a package 'models' (dpt_head.py imports
    # models.backbone), build it from the downloaded files
    import importlib.util
    import types

    saved = {k: sys.modules.get(k) for k in ("models", "models.backbone", "models.dpt_head", "models.regressor")}
    package = types.ModuleType("models"); package.__path__ = []
    sys.modules["models"] = package
    try:
        loaded = {}
        for name in ("backbone", "dpt_head", "regressor"):
            path = resource(params, name)
            module = importlib.util.module_from_spec(importlib.util.spec_from_loader("models." + name, loader=None))
            sys.modules["models." + name] = module
            with open(path, "rb") as f:
                exec(compile(f.read(), path, "exec"), module.__dict__)
            setattr(package, name, module)
            loaded[name] = module
        return loaded
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

def _ch_load(path, torch):
    # Safe loader first. Lightning checkpoints (the quantile network) also hold
    # pickled classes, for those a restricted unpickler that only rebuilds
    # tensors: every other class becomes an inert stand-in, nothing is called.
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        pass

    import collections
    import pickle
    import types

    class _Stub(dict):
        def __init__(self, *args, **kwargs):
            pass
        def __setstate__(self, state):
            pass

    allowed = {("collections", "OrderedDict"): collections.OrderedDict}

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in allowed:
                return allowed[(module, name)]
            if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_parameter"):
                return super().find_class(module, name)
            if module == "torch" and (name.endswith("Storage") or name in ("float32", "float16", "bfloat16")):
                return super().find_class(module, name)
            return _Stub

    module = types.SimpleNamespace(__name__="ch_pickle", Unpickler=_Unpickler,
        load=lambda f, **kwargs: _Unpickler(f, **kwargs).load())
    log("checkpoint loaded with the restricted unpickler (tensors only)")
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=module)

def _ch_model(params, torch, modules, variant):
    import torch.nn as nn

    res, huge, quantized = _CH_CHECKPOINTS[variant]

    class SSLAE(nn.Module):   # as in inference.py
        def __init__(self):
            super().__init__()
            if huge:
                self.backbone = modules["backbone"].SSLVisionTransformer(
                    embed_dim=1280, num_heads=20, out_indices=(9, 16, 22, 29), depth=32, pretrained=None)
                self.decode_head = modules["dpt_head"].DPTHead(
                    classify=True, in_channels=(1280, 1280, 1280, 1280), embed_dims=1280,
                    post_process_channels=[160, 320, 640, 1280])
            else:
                self.backbone = modules["backbone"].SSLVisionTransformer(pretrained=None)
                self.decode_head = modules["dpt_head"].DPTHead(classify=True, n_bins=256)

        def forward(self, x):
            return self.decode_head(self.backbone(x))

    model = SSLAE().eval()
    checkpoint = _ch_load(resource(params, res), torch)

    if quantized:
        model = torch.quantization.quantize_dynamic(model,
            {torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d}, dtype=torch.qint8)
        state = checkpoint
    else:
        state = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint

    result = model.load_state_dict(state, strict=False)   # strict=False as the reference
    # mask_token is only used for DINOv2's masked pretraining, not for inference
    missing = [k for k in result.missing_keys if not k.endswith("mask_token")]
    if missing:
        raise RuntimeError("checkpoint does not fit the model, %d missing keys (e.g. %s)"
            % (len(missing), missing[0]))
    if result.unexpected_keys:
        log("%d unexpected keys in the checkpoint ignored" % len(result.unexpected_keys))
    return model.eval()

def _ch_aerial_norm(rgb, valid, params, torch, modules):
    # global version of the reference's normtype 2: target 5th / 95th
    # percentiles from the quantile network (median over up to 64 tiles),
    # input percentiles of the whole grid
    import numpy as np

    checkpoint = _ch_load(resource(params, "normalization"), torch)
    state = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    state = {k.replace("backbone.", ""): v for k, v in state.items()}
    net = modules["regressor"].RNet(n_classes=6).eval()
    net.load_state_dict(state)

    nch, nrows, ncols = rgb.shape
    t = _CH_TILE
    origins = [(y, x) for y in range(0, max(1, nrows - t + 1), t) for x in range(0, max(1, ncols - t + 1), t)
               if nrows >= t and ncols >= t and valid[y:y + t, x:x + t].mean() > 0.9]
    if not origins:
        raise RuntimeError("the aerial normalization needs at least one valid tile of %d x %d cells" % (t, t))
    step = max(1, len(origins) // 64)
    tiles = np.stack([rgb[:, y:y + t, x:x + t] for y, x in origins[::step][:64]])

    with torch.inference_mode():
        target = net(torch.from_numpy(np.ascontiguousarray(tiles))).numpy()
    target = np.median(target, axis=0)   # p5 r, g, b, p95 r, g, b

    sample = rgb[:, valid][:, ::max(1, int(valid.sum()) // 1000000)]   # at most ~1e6 cells
    p5, p95 = np.percentile(sample, 5, axis=1), np.percentile(sample, 95, axis=1)
    log("aerial normalization: input p5 %s p95 %s -> target p5 %s p95 %s" % (
        np.round(p5, 3), np.round(p95, 3), np.round(target[:3], 3), np.round(target[3:], 3)))

    for b in range(3):
        span = max(float(p95[b] - p5[b]), 1e-6)
        rgb[b] = (rgb[b] - p5[b]) * ((target[3 + b] - target[b]) / span) + target[b]

def _ch_tiled(data, valid, run_batch, margin, batch, p0=15.0, p1=95.0):
    # reflect padded 256 tiles, each keeps its inner part (tile - 2 margin),
    # the kept parts cover the grid exactly
    import numpy as np

    nch, nrows, ncols = data.shape
    t = _CH_TILE
    step = t - 2 * margin
    ny, nx = -(-nrows // step), -(-ncols // step)
    mode = "reflect" if min(nrows, ncols) > 1 else "edge"
    padded = np.pad(data, ((0, 0), (margin, ny * step - nrows + margin), (margin, nx * step - ncols + margin)), mode=mode)

    cores = [(iy * step, ix * step) for iy in range(ny) for ix in range(nx)
             if valid[iy * step:(iy + 1) * step, ix * step:(ix + 1) * step].any()]
    log("%d tiles of %d x %d cells, margin %d" % (len(cores), t, t, margin))

    out = np.full((nrows, ncols), np.nan, np.float32)
    for i in range(0, len(cores), batch):
        chunk = cores[i:i + batch]
        x = np.stack([padded[:, cy:cy + t, cx:cx + t] for cy, cx in chunk])
        h = np.asarray(run_batch(np.ascontiguousarray(x)), np.float32)
        for n, (cy, cx) in enumerate(chunk):
            ye, xe = min(cy + step, nrows), min(cx + step, ncols)
            out[cy:ye, cx:xe] = h[n, margin:margin + ye - cy, margin:margin + xe - cx]
        progress(p0 + (p1 - p0) * min(i + batch, len(cores)) / len(cores))

    out[~valid] = np.nan
    return out

def predict(data, params):
    import numpy as np

    if data.shape[0] != 3:
        raise RuntimeError("the canopy height model needs red, green and blue, got %d bands" % data.shape[0])

    valid = ~np.isnan(data).any(axis=0)
    if not valid.any():
        raise RuntimeError("all input cells are NoData")

    variant = params.get("model") or "satellite"
    if variant not in _CH_CHECKPOINTS:
        raise RuntimeError("unknown model '%s'" % variant)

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
    log("loading the canopy height model (%s, the first run downloads the checkpoint)" % variant)
    import torch

    modules = _ch_modules(params)
    progress(3)

    normalization = params.get("normalization") or "auto"
    if normalization == "auto":
        normalization = "aerial" if variant == "aerial" else "none"
    if normalization == "aerial":
        _ch_aerial_norm(data, valid, params, torch, modules)
    progress(8)

    for b in range(3):
        data[b] -= _CH_MEAN[b]
        data[b] /= _CH_STD[b]

    model = _ch_model(params, torch, modules, variant)

    quantized = _CH_CHECKPOINTS[variant][2]
    device = params.get("device")
    if quantized:
        if device and device != "cpu":
            log("the compressed (quantized) checkpoints run on the CPU only")
        device = "cpu"
    elif not device:
        mps = getattr(torch.backends, "mps", None)
        device = "cuda" if torch.cuda.is_available() else "mps" if mps and mps.is_available() else "cpu"
    model.to(device)
    log("torch %s, device %s, normalization %s" % (torch.__version__, device, normalization))
    progress(15)

    def run_batch(x):
        t = torch.from_numpy(x).to(device)
        with torch.inference_mode():
            return (10.0 * model(t)).relu()[:, 0].float().cpu().numpy()   # metres

    margin = min(int(params.get("margin", 32)), _CH_TILE // 2 - 8)
    t0 = time.time()
    chm = _ch_tiled(data, valid, run_batch, margin, max(1, int(params.get("batch_size", 4))))
    log("inference finished after %.1f s" % (time.time() - t0))

    return chm[None], ["Canopy Height"], float("nan")

run(predict)
