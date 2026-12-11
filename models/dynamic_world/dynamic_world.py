# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 J. Spitzmueller

# Model part of the Dynamic World land cover tool.
# Appended to DL_Protocol_Script (dl_protocol.py).
#
# Dynamic World (Brown et al. 2022, Google with National
# Geographic and the World Resources Institute) is
# published as TensorFlow SavedModel. This tool uses the
# PyTorch port by C. Robinson
# (github.com/calebrob6/dynamic_world_pytorch, Apache-2.0),
# whose converted weights match the SavedModel within
# float32 rounding. Model code (dynamic_world.py) and
# weights are fetched from a pinned commit on the first
# run, checked against their sha256 and cached.
#
# Preprocessing as in Google's single_image_runner.ipynb:
# Sentinel-2 L1C, bands B2 B3 B4 B5 B6 B7 B8 B11 B12 on
# 10 m, reflectance x 10000, log(x * 0.005 + 1), per band
# percentile scaling, sigmoid. Output: softmax over 9
# classes, 0 water ... 8 snow and ice.

_DW_URL   = "https://raw.githubusercontent.com/calebrob6/dynamic_world_pytorch/%s/%s"
_DW_REF   = "626dc9114145f31534c5d6cebd28816f81c5e284"
_DW_FILES = {   # path in the repository: sha256
    "dynamic_world.py"        : "70dbb8107cfdcd672ee16aaba4bbb97b48f08f1a07970a6e6466104c3c0afaff",
    "weights/dynamic_world.pt": "a70b3a60ceec1bd468dee75b94d30c511ecfbf19b31cd4a3c205c3dc2b8efb94",
}

_DW_CLASSES = ["Water", "Trees", "Grass", "Flooded vegetation", "Crops",
               "Shrub and scrub", "Built area", "Bare ground", "Snow and ice"]

_DW_NORM_PERCENTILES = [   # log space 30/70 percentiles, from single_image_runner.ipynb
    [1.7417268007636313, 2.023298706048351],
    [1.7261204997060209, 2.038905204308012],
    [1.6798346251414997, 2.179592821212937],
    [1.7734969472909623, 2.2890068333026603],
    [2.289154079164943 , 2.6171674549378166],
    [2.382939712192371 , 2.773418590375327],
    [2.3828939530384052, 2.7578332604178284],
    [2.1952484264967844, 2.789092484314204],
    [1.554812948247501 , 2.4140534947492487],
]

def _dw_file(name):
    # cached copy of a file of the pinned commit, verified on every use
    import hashlib
    import urllib.request

    path = _cache_dir("dynamic_world", _DW_REF[:12], os.path.basename(name))

    if not os.path.exists(path):
        url = _DW_URL % (_DW_REF, name)
        log("downloading %s" % url)
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".part", "wb") as f:
            f.write(content)
        os.replace(path + ".part", path)

    with open(path, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()

    if sha256 != _DW_FILES[name]:
        os.remove(path)   # next run downloads again
        raise RuntimeError("checksum mismatch for %s (got %s, expected %s), the cached file was removed"
            % (name, sha256, _DW_FILES[name]))
    return path

def _dw_model(torch):
    import importlib.util

    path = _dw_file("dynamic_world.py")
    with open(path, "rb") as f:
        code = f.read()

    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("dw_pytorch", loader=None))
    exec(compile(code, path, "exec"), module.__dict__)

    model = module.DynamicWorld()
    state = torch.load(_dw_file("weights/dynamic_world.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

def _dw_tiled(data, valid, run_batch, nclasses, tile, margin, batch, keep_probs, p0=10.0, p1=95.0):
    # Grid reflect padded, tiles step by tile - 2 * margin and only their inner
    # part is kept, so the kept parts cover the grid exactly. Tile origins stay
    # on even cells, like the 2x downsampling inside the network on the full grid.
    import numpy as np

    nch, nrows, ncols = data.shape
    step = tile - 2 * margin
    if step < 2:
        raise RuntimeError("margin too large for tile size %d" % tile)

    ny, nx = -(-nrows // step), -(-ncols // step)
    mode = "reflect" if min(nrows, ncols) > 1 else "edge"
    padded = np.pad(data, ((0, 0), (margin, ny * step - nrows + margin), (margin, nx * step - ncols + margin)), mode=mode)

    cores = [(iy * step, ix * step) for iy in range(ny) for ix in range(nx)
             if valid[iy * step:(iy + 1) * step, ix * step:(ix + 1) * step].any()]
    log("%d tiles of %d x %d cells, margin %d" % (len(cores), tile, tile, margin))

    classes = np.full((nrows, ncols), np.nan, np.float32)
    score = np.full((nrows, ncols), np.nan, np.float32)
    probs = np.full((nclasses, nrows, ncols), np.nan, np.float32) if keep_probs else None

    for i in range(0, len(cores), batch):
        chunk = cores[i:i + batch]
        x = np.stack([padded[:, cy:cy + tile, cx:cx + tile] for cy, cx in chunk])
        p = np.asarray(run_batch(np.ascontiguousarray(x)), np.float32)
        if p.shape != (len(chunk), nclasses, tile, tile):
            raise RuntimeError("model returned %s, expected %s" % (p.shape, (len(chunk), nclasses, tile, tile)))

        best, conf = p.argmax(axis=1), p.max(axis=1)
        for n, (cy, cx) in enumerate(chunk):
            ye, xe = min(cy + step, nrows), min(cx + step, ncols)
            classes[cy:ye, cx:xe] = best[n, margin:margin + ye - cy, margin:margin + xe - cx]
            score  [cy:ye, cx:xe] = conf[n, margin:margin + ye - cy, margin:margin + xe - cx]
            if keep_probs:
                probs[:, cy:ye, cx:xe] = p[n, :, margin:margin + ye - cy, margin:margin + xe - cx]

        progress(p0 + (p1 - p0) * min(i + batch, len(cores)) / len(cores))

    classes[~valid] = np.nan
    score[~valid] = np.nan
    if keep_probs:
        probs[:, ~valid] = np.nan
    return classes, score, probs

def predict(data, params):
    import numpy as np

    if data.shape[0] != 9:
        raise RuntimeError("Dynamic World needs 9 bands (B2, B3, B4, B5, B6, B7, B8, B11, B12), got %d" % data.shape[0])

    valid = ~np.isnan(data).any(axis=0)
    if not valid.any():
        raise RuntimeError("all input cells are NoData")

    #-----------------------------------------------------
    log("loading Dynamic World (PyTorch port, %s)" % _DW_REF[:7])
    import torch

    model = _dw_model(torch)

    device = params.get("device")
    if not device:
        mps = getattr(torch.backends, "mps", None)
        device = "cuda" if torch.cuda.is_available() else "mps" if mps and mps.is_available() else "cpu"
    model.to(device)
    log("torch %s, device %s" % (torch.__version__, device))

    #-----------------------------------------------------
    # to reflectance x 10000, then Dynamic World's normalization
    scale  = float(params.get("scale")  or 10000.0)
    offset = float(params.get("offset") or 0.0)
    norm   = np.asarray(_DW_NORM_PERCENTILES, np.float32)

    for b in range(9):
        band = data[b]
        band += offset
        band *= 10000.0 / scale
        np.maximum(band, 0, out=band)          # log() of negative values, e.g. offset artefacts
        band *= 0.005
        np.log1p(band, out=band)
        band -= norm[b, 0]
        band /= norm[b, 1]
        band *= 5.0
        band -= 1.0
        np.exp(band, out=band)
        band /= band + 1.0
    np.nan_to_num(data, copy=False, nan=0.0)
    progress(8)

    def run_batch(x):
        t = torch.from_numpy(x).to(device)
        with torch.inference_mode():
            return model(t).softmax(dim=1).float().cpu().numpy()

    keep_probs = bool(params.get("probabilities"))
    margin = int(params.get("margin", 32)) // 2 * 2   # even, see _dw_tiled()

    t0 = time.time()
    classes, score, probs = _dw_tiled(data, valid, run_batch, len(_DW_CLASSES),
        tile=max(16, int(params.get("tile_size", 1024)) // 2 * 2), margin=margin,
        batch=max(1, int(params.get("batch_size", 1))), keep_probs=keep_probs)
    log("inference finished after %.1f s" % (time.time() - t0))

    bands, names = [classes, score], ["Dynamic World", "Confidence"]
    if keep_probs:
        bands += list(probs)
        names += _DW_CLASSES
    return np.stack(bands), names, float("nan")

run(predict)
