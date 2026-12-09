// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_tofmapper_py.h                                   //
//                                                      //
//  Model part of the TOFMapper tool (trees outside     //
//  forest). Appended to DL_Protocol_Script.            //
//                                                      //
//  The FT-UNetFormer architecture is not part of this  //
//  library: geoseg/models/FTUNetFormer.py (GPL-3.0) is //
//  fetched from github.com/Moerizzy/TOFMapper on the   //
//  first run, cached, and loaded with the deprecated   //
//  timm.models.layers import replaced by timm.layers.  //
//  $SAGA_DEEP_LEARNING_TOFMAPPER_SOURCE may point to  //
//  a local copy                                        //
//  (fork, offline use).                                //
//                                                      //
//  Inference written after TOFMapper's                 //
//  inference_with_overlap.py: RGB uint8, albumentations//
//  Normalize() defaults (ImageNet mean/std, /255),     //
//  1024 px patches, keep ratio 0.7 (margin 154),       //
//  reflect padding, softmax, argmax. Classes:          //
//  0 background, 1 forest, 2 patch, 3 linear, 4 tree.  //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_tofmapper_py_H
#define HEADER_INCLUDED__dl_tofmapper_py_H

static const char *DL_TOFMapper_Script = R"PY(
# SPDX-License-Identifier: GPL-3.0-or-later

_TOF_URL     = "https://raw.githubusercontent.com/Moerizzy/TOFMapper/%s/geoseg/models/FTUNetFormer.py"
_TOF_REF     = "main"   # TODO: pin to a commit once tested
_TOF_CLASSES = ["Background", "Forest", "Patch", "Linear", "Tree"]
_TOF_MEAN    = [0.485, 0.456, 0.406]   # albumentations Normalize() defaults
_TOF_STD     = [0.229, 0.224, 0.225]


def _tof_module(ref):
    import hashlib
    import importlib.util
    import urllib.request

    path = os.environ.get("SAGA_DEEP_LEARNING_TOFMAPPER_SOURCE")
    if path:
        log("model code from %s" % path)
    else:
        path = _cache_dir("tofmapper", ref, "FTUNetFormer.py")
        if not os.path.exists(path):
            url = _TOF_URL % ref
            log("downloading model code: %s" % url)
            with urllib.request.urlopen(url, timeout=60) as response:
                code = response.read()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + ".part", "wb") as f:
                f.write(code)
            os.replace(path + ".part", path)

    with open(path, "rb") as f:
        code = f.read()
    log("model code sha256 %s" % hashlib.sha256(code).hexdigest())

    # timm moved these helpers, the old path is only a deprecated alias
    text = code.decode("utf-8").replace("from timm.models.layers import", "from timm.layers import")

    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("tof_ftunetformer", loader=None))
    exec(compile(text, path, "exec"), module.__dict__)
    return module


def _tof_checkpoint(path, torch, trusted):
    # Lightning checkpoints hold more than tensors (hyper parameters, callback
    # states). First try the safe loader; if that refuses, and only if the user
    # trusts the file, unpickle with stand-ins for classes that are not installed
    # (e.g. pytorch_lightning), so the training framework is not needed.
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        if not trusted:
            raise RuntimeError("the checkpoint can not be loaded with the safe loader (%s). "
                "Enable 'Trust Checkpoint' if the file comes from a source you trust." % str(e).splitlines()[0])

    import pickle
    import types

    class _Stub(dict):
        def __init__(self, *args, **kwargs):
            pass
        def __setstate__(self, state):
            pass

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            try:
                return super().find_class(module, name)
            except (ImportError, AttributeError):
                return _Stub

    module = types.SimpleNamespace(__name__="tof_pickle", Unpickler=_Unpickler,
        load=lambda f, **kwargs: _Unpickler(f, **kwargs).load())
    log("loading the trusted checkpoint without the safe loader")
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=module)


def _tof_state(checkpoint, model):
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    wanted = set(model.state_dict().keys())

    best, best_n = "", -1   # module prefix of the Lightning wrapper, e.g. 'net.'
    for prefix in ("net.", "model.", "module.", "net.module.", ""):
        n = sum(1 for k in state if k.startswith(prefix) and k[len(prefix):] in wanted)
        if n > best_n:
            best, best_n = prefix, n

    state = {k[len(best):]: v for k, v in state.items() if k.startswith(best)}
    missing, unexpected = sorted(wanted - set(state)), sorted(set(state) - wanted)
    if missing or unexpected:
        raise RuntimeError("checkpoint does not fit FT-UNetFormer (prefix '%s'): %d missing, e.g. %s; %d unexpected, e.g. %s"
            % (best, len(missing), missing[:3], len(unexpected), unexpected[:3]))
    log("checkpoint: %d tensors, prefix '%s'" % (len(state), best))
    return state


def _tiled_reflect(data, valid, run_batch, nclasses, tile, margin, batch, p0=10.0, p1=95.0):
    # Like TOFMapper: the grid is reflect padded, tiles step by tile - 2 * margin
    # and only their inner part is kept, so the kept parts cover the grid exactly.
    import numpy as np

    nch, nrows, ncols = data.shape
    step = tile - 2 * margin
    if step < 1:
        raise RuntimeError("margin too large for tile size %d" % tile)

    ny, nx = -(-nrows // step), -(-ncols // step)
    mode = "reflect" if min(nrows, ncols) > 1 else "edge"
    padded = np.pad(data, ((0, 0), (margin, ny * step - nrows + margin), (margin, nx * step - ncols + margin)), mode=mode)

    cores = [(iy * step, ix * step) for iy in range(ny) for ix in range(nx)
             if valid[iy * step:(iy + 1) * step, ix * step:(ix + 1) * step].any()]
    log("%d tiles of %d x %d cells, margin %d" % (len(cores), tile, tile, margin))

    classes = np.full((nrows, ncols), np.nan, np.float32)
    score = np.full((nrows, ncols), np.nan, np.float32)

    for i in range(0, len(cores), batch):
        chunk = cores[i:i + batch]
        x = np.stack([padded[:, cy:cy + tile, cx:cx + tile] for cy, cx in chunk])   # padded origin = core - margin
        p = np.asarray(run_batch(np.ascontiguousarray(x)), np.float32)
        if p.shape != (len(chunk), nclasses, tile, tile):
            raise RuntimeError("model returned %s, expected %s" % (p.shape, (len(chunk), nclasses, tile, tile)))

        best, conf = p.argmax(axis=1), p.max(axis=1)
        for n, (cy, cx) in enumerate(chunk):
            ye, xe = min(cy + step, nrows), min(cx + step, ncols)
            classes[cy:ye, cx:xe] = best[n, margin:margin + ye - cy, margin:margin + xe - cx]
            score  [cy:ye, cx:xe] = conf[n, margin:margin + ye - cy, margin:margin + xe - cx]

        progress(p0 + (p1 - p0) * min(i + batch, len(cores)) / len(cores))

    classes[~valid] = np.nan
    score[~valid] = np.nan
    return classes, score


def predict(data, params):
    import numpy as np

    if data.shape[0] != 3:
        raise RuntimeError("TOFMapper needs 3 bands (red, green, blue), got %d" % data.shape[0])

    weights = params.get("weights") or ""
    if not os.path.isfile(weights):
        raise RuntimeError("model weights not found: '%s'" % weights)

    valid = ~np.isnan(data).any(axis=0)
    if not valid.any():
        raise RuntimeError("all input cells are NoData")

    #-----------------------------------------------------
    log("loading FT-UNetFormer")
    import torch

    module = _tof_module(params.get("ref") or _TOF_REF)
    model = module.ft_unetformer(pretrained=False, num_classes=len(_TOF_CLASSES), decoder_channels=256)
    model.load_state_dict(_tof_state(_tof_checkpoint(weights, torch, bool(params.get("trusted"))), model), strict=True)
    model.eval()

    device = params.get("device")
    if not device:
        mps = getattr(torch.backends, "mps", None)
        device = "cuda" if torch.cuda.is_available() else "mps" if mps and mps.is_available() else "cpu"
    half = bool(params.get("half")) and device == "cuda"
    model.to(device)
    log("torch %s, device %s%s" % (torch.__version__, device, ", half precision" if half else ""))

    #-----------------------------------------------------
    # 8 bit (as is, or a range stretched to 0..255, then truncated like the
    # reference's uint8 cast), then ImageNet standardization
    lo, hi = params.get("min"), params.get("max")
    for b in range(3):
        band = data[b]
        if lo is not None and hi is not None:
            band -= float(lo)
            band *= 255.0 / max(float(hi) - float(lo), 1e-12)
        np.clip(band, 0, 255, out=band)
        np.floor(band, out=band)
        band /= 255.0
        band -= _TOF_MEAN[b]
        band /= _TOF_STD[b]
    np.nan_to_num(data, copy=False, nan=0.0)
    progress(8)

    def run_batch(x):
        t = torch.from_numpy(x).to(device)
        with torch.inference_mode():
            if half:
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(t)
            else:
                logits = model(t)
        logits = logits.float().cpu().numpy()
        logits -= logits.max(axis=1, keepdims=True)   # softmax
        np.exp(logits, out=logits)
        logits /= logits.sum(axis=1, keepdims=True)
        return logits

    t0 = time.time()
    classes, score = _tiled_reflect(data, valid, run_batch, len(_TOF_CLASSES),
        tile=1024, margin=int(params.get("margin", 154)), batch=max(1, int(params.get("batch_size", 1))))
    log("inference finished after %.1f s" % (time.time() - t0))

    return np.stack([classes, score]), ["Trees Outside Forest", "Confidence"], float("nan")


run(predict)
)PY";

#endif // #ifndef HEADER_INCLUDED__dl_tofmapper_py_H
