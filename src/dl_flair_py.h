// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_flair_py.h                                       //
//                                                      //
//  Model part of the FLAIR land cover tool. Appended   //
//  to DL_Protocol_Script (dl_protocol_py.h).           //
//                                                      //
//  Follows IGN's zone_detect (github.com/IGNF/FLAIR-1)://
//  - smp U-Net, ResNet-34 encoder, 19 output classes   //
//  - weights: strip 'model.seg_model.', strict load    //
//  - per channel (x - mean) / std on 8 bit values      //
//  - tiles of 512, prediction cropped by a margin      //
//  - classes 15, 16, 17, 19 are deactivated            //
//                                                      //
//  _tiled_predict() is model independent: any model    //
//  that maps (N, C, T, T) to class scores (N, K, T, T) //
//  can use it. Candidate for the shared protocol part. //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_flair_py_H
#define HEADER_INCLUDED__dl_flair_py_H

static const char *DL_FLAIR_Script = R"PY(
# SPDX-License-Identifier: GPL-3.0-or-later

_FLAIR_MODELS = {   # Hugging Face repository, weights file
    "rgbi": ("IGNF/FLAIR-INC_rgbi_15cl_resnet34-unet", "FLAIR-INC_rgbi_15cl_resnet34-unet_weights.pth"),
    "rgb" : ("IGNF/FLAIR-INC_rgb_15cl_resnet34-unet" , "FLAIR-INC_rgb_15cl_resnet34-unet_weights.pth" ),
}

_FLAIR_MEANS = [105.08, 110.87, 101.82, 106.38]   # R, G, B, NIR (model cards)
_FLAIR_STDS  = [ 52.17,  45.38,  44.00,  39.69]
_FLAIR_OFF   = [14, 15, 16, 18]                   # 0-based: clear cut, mixed, ligneous, other


def _load_smp_state(path, torch):
    # plain state dict or Lightning checkpoint, with or without a module prefix
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    anchor = "encoder.conv1.weight"
    keys = [k for k in state.keys() if k.endswith(anchor)]
    if not keys:
        raise RuntimeError("weights do not look like a segmentation_models_pytorch ResNet model")
    prefix = keys[0][:-len(anchor)]
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


def _tiled_predict(data, valid, run_batch, nclasses, tile=512, margin=128, batch=4, p0=10.0, p1=95.0):
    # data: float32 (C, H, W), already normalized, invalid cells may hold anything
    # run_batch(float32 (N, C, tile, tile)) -> class scores (N, K, tile, tile), K = nclasses
    # Each tile contributes only its core (tile minus margin on every side),
    # the cores cover the grid without gaps or overlap.
    import numpy as np

    nch, nrows, ncols = data.shape
    step = tile - 2 * margin
    if step < 1:
        raise RuntimeError("margin too large for tile size %d" % tile)

    cores = [(y, x) for y in range(0, nrows, step) for x in range(0, ncols, step)
             if valid[y:y + step, x:x + step].any()]
    log("%d tiles of %d x %d cells, margin %d" % (len(cores), tile, tile, margin))

    classes = np.zeros((nrows, ncols), np.uint8)
    score = np.full((nrows, ncols), np.nan, np.float32)

    for i in range(0, len(cores), batch):
        chunk = cores[i:i + batch]
        x = np.zeros((len(chunk), nch, tile, tile), np.float32)   # zeros outside the grid
        for n, (cy, cx) in enumerate(chunk):
            y0, x0 = cy - margin, cx - margin                     # tile origin, may be negative
            ys, xs = max(y0, 0), max(x0, 0)
            ye, xe = min(y0 + tile, nrows), min(x0 + tile, ncols)
            x[n, :, ys - y0:ye - y0, xs - x0:xe - x0] = data[:, ys:ye, xs:xe]

        scores = np.asarray(run_batch(x), np.float32)
        if scores.shape != (len(chunk), nclasses, tile, tile):
            raise RuntimeError("model returned %s, expected %s" % (scores.shape, (len(chunk), nclasses, tile, tile)))

        best = scores.argmax(axis=1)
        conf = scores.max(axis=1)
        for n, (cy, cx) in enumerate(chunk):
            ye, xe = min(cy + step, nrows), min(cx + step, ncols)
            classes[cy:ye, cx:xe] = best[n, margin:margin + ye - cy, margin:margin + xe - cx] + 1
            score  [cy:ye, cx:xe] = conf[n, margin:margin + ye - cy, margin:margin + xe - cx]

        progress(p0 + (p1 - p0) * min(i + batch, len(cores)) / len(cores))

    classes[~valid] = 0
    score[~valid] = np.nan
    return classes, score


def predict(data, params):
    import numpy as np

    nbands, nrows, ncols = data.shape
    variant = params.get("model", "rgbi")
    repo, filename = _FLAIR_MODELS[variant]

    valid = ~np.isnan(data).any(axis=0)
    if not valid.any():
        raise RuntimeError("all input cells are NoData")

    #-----------------------------------------------------
    log("loading FLAIR %s (the first run downloads the model weights)" % variant.upper())
    import torch
    import segmentation_models_pytorch as smp
    from huggingface_hub import hf_hub_download

    state = _load_smp_state(hf_hub_download(repo, filename), torch)
    nchannels = int(state["encoder.conv1.weight"].shape[1])
    nclasses = int(state["segmentation_head.0.weight"].shape[0])
    if nchannels != nbands:
        raise RuntimeError("%s expects %d bands, got %d" % (filename, nchannels, nbands))

    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=nchannels, classes=nclasses)
    model.load_state_dict(state, strict=True)
    model.eval()

    device = params.get("device")
    if not device:
        mps = getattr(torch.backends, "mps", None)
        device = "cuda" if torch.cuda.is_available() else "mps" if mps and mps.is_available() else "cpu"
    half = bool(params.get("half")) and device == "cuda"
    model.to(device)
    log("%s: %d bands, %d classes, torch %s, device %s%s" % (
        filename, nchannels, nclasses, torch.__version__, device, ", half precision" if half else ""))

    #-----------------------------------------------------
    # 8 bit as is, or a given range stretched to 0..255, then FLAIR's standardization
    lo, hi = params.get("min"), params.get("max")
    for b in range(nbands):
        band = data[b]
        if lo is not None and hi is not None:
            band -= float(lo)
            band *= 255.0 / max(float(hi) - float(lo), 1e-12)
            np.clip(band, 0, 255, out=band)
        band -= _FLAIR_MEANS[b]
        band /= _FLAIR_STDS[b]
    np.nan_to_num(data, copy=False, nan=0.0)
    progress(8)

    off = [k for k in _FLAIR_OFF if k < nclasses]

    def run_batch(x):
        t = torch.from_numpy(x).to(device)
        with torch.inference_mode():
            if half:
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(t)
            else:
                logits = model(t)
        logits = logits.float().cpu().numpy()
        logits[:, off] = -np.inf                       # deactivated classes never win
        logits -= logits.max(axis=1, keepdims=True)    # softmax
        np.exp(logits, out=logits)
        logits /= logits.sum(axis=1, keepdims=True)
        return logits

    t0 = time.time()
    classes, score = _tiled_predict(data, valid, run_batch, nclasses,
        tile=512, margin=int(params.get("margin", 128)), batch=max(1, int(params.get("batch_size", 4))))
    log("inference finished after %.1f s" % (time.time() - t0))

    out = np.empty((2, nrows, ncols), np.float32)
    out[0] = classes                                   # 1..19, 0 = NoData
    out[1] = score
    return out, ["FLAIR Land Cover", "Confidence"], float("nan")


run(predict)
)PY";

#endif // #ifndef HEADER_INCLUDED__dl_flair_py_H
