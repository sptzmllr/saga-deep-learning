// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_sen2sr_py.h                                      //
//                                                      //
//  Model part of the SEN2SR super-resolution tool.     //
//  Appended to DL_Protocol_Script (dl_protocol_py.h).  //
//                                                      //
//  Follows the sen2sr examples (pypi.org/project/      //
//  sen2sr): models via mlstac from Hugging Face,       //
//  reflectance = value / 10000, nan -> 0, tiles of     //
//  128 cells with overlap (predict_large uses 32).     //
//  Own tiling instead of predict_large() for progress  //
//  and to keep the output on the CPU.                  //
//                                                      //
//  The scale factor is read from the model's output,   //
//  so x4 and x1 (20 m bands to 10 m on the 10 m grid)  //
//  models go through the same code.                    //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_sen2sr_py_H
#define HEADER_INCLUDED__dl_sen2sr_py_H

static const char *DL_SEN2SR_Script = R"PY(
# SPDX-License-Identifier: GPL-3.0-or-later

_S2_ALL = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]

_SEN2SR_MODELS = {   # subfolder on Hugging Face, input bands in model order
    "main" : ("SEN2SRLite/main"              , _S2_ALL),
    "rgbn" : ("SEN2SRLite/NonReference_RGBN_x4", ["B04", "B03", "B02", "B08"]),
    "rswir": ("SEN2SRLite/Reference_RSWIR_x2", _S2_ALL),
}

_SEN2SR_URL = "https://huggingface.co/tacofoundation/sen2sr/resolve/main/%s/mlm.json"

_SEN2SR_NAMES = {   # output band names by output band count
    10: _S2_ALL,
    4 : ["B04", "B03", "B02", "B08"],
    6 : ["B05", "B06", "B07", "B8A", "B11", "B12"],
}


def _tiled_sr(data, valid, run_batch, tile=128, margin=16, batch=16, p0=10.0, p1=95.0):
    # data: float32 (C, H, W), run_batch(float32 (N, C, tile, tile)) -> (N, K, tile*f, tile*f)
    # K and the integer factor f come from the first batch. Each tile contributes
    # only its core (tile minus margin on every side), the cores cover the grid.
    import numpy as np

    nch, nrows, ncols = data.shape
    step = tile - 2 * margin
    if step < 1:
        raise RuntimeError("margin too large for tile size %d" % tile)

    cores = [(y, x) for y in range(0, nrows, step) for x in range(0, ncols, step)
             if valid[y:y + step, x:x + step].any()]
    if not cores:
        raise RuntimeError("all input cells are NoData")
    log("%d tiles of %d x %d cells, margin %d" % (len(cores), tile, tile, margin))

    out, f = None, None
    for i in range(0, len(cores), batch):
        chunk = cores[i:i + batch]
        x = np.zeros((len(chunk), nch, tile, tile), np.float32)   # zeros outside the grid
        for n, (cy, cx) in enumerate(chunk):
            y0, x0 = cy - margin, cx - margin
            ys, xs = max(y0, 0), max(x0, 0)
            ye, xe = min(y0 + tile, nrows), min(x0 + tile, ncols)
            x[n, :, ys - y0:ye - y0, xs - x0:xe - x0] = data[:, ys:ye, xs:xe]

        y = np.asarray(run_batch(x), np.float32)

        if out is None:
            if y.ndim != 4 or y.shape[0] != len(chunk) or y.shape[2] % tile or y.shape[2] != y.shape[3]:
                raise RuntimeError("model returned %s for input %s" % (y.shape, x.shape))
            f = y.shape[2] // tile
            log("output: %d bands, factor %d (%d x %d cells)" % (y.shape[1], f, ncols * f, nrows * f))
            out = np.full((y.shape[1], nrows * f, ncols * f), np.nan, np.float32)

        for n, (cy, cx) in enumerate(chunk):
            ye, xe = min(cy + step, nrows), min(cx + step, ncols)
            out[:, cy * f:ye * f, cx * f:xe * f] = \
                y[n, :, margin * f:(margin + ye - cy) * f, margin * f:(margin + xe - cx) * f]

        progress(p0 + (p1 - p0) * min(i + batch, len(cores)) / len(cores))

    if f > 1:
        invalid = np.repeat(np.repeat(~valid, f, axis=0), f, axis=1)
    else:
        invalid = ~valid
    out[:, invalid] = np.nan
    return out


def predict(data, params):
    import numpy as np

    variant = params.get("model", "rgbn")
    subfolder, bands = _SEN2SR_MODELS[variant]
    if data.shape[0] != len(bands):
        raise RuntimeError("%s needs %d bands (%s), got %d" % (subfolder, len(bands), ", ".join(bands), data.shape[0]))

    valid = ~np.isnan(data).any(axis=0)
    if not valid.any():
        raise RuntimeError("all input cells are NoData")

    scale = float(params.get("scale") or 10000.0)   # value of reflectance 1.0
    data /= scale
    np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    #-----------------------------------------------------
    log("loading SEN2SR %s" % subfolder)
    import torch
    import mlstac
    import sen2sr   # noqa: F401, the compiled model may need its layers

    path = _cache_dir("sen2sr", subfolder.replace("/", "_"))
    if not os.path.exists(os.path.join(path, "mlm.json")):
        log("downloading model to %s" % path)
        os.makedirs(path, exist_ok=True)
        mlstac.download(file=_SEN2SR_URL % subfolder, output_dir=path)

    device = params.get("device")
    if not device:
        mps = getattr(torch.backends, "mps", None)
        device = "cuda" if torch.cuda.is_available() else "mps" if mps and mps.is_available() else "cpu"

    model = mlstac.load(path).compiled_model(device=device)
    if hasattr(model, "eval"):
        model.eval()
    log("torch %s, device %s" % (torch.__version__, device))

    def run_batch(x):
        t = torch.from_numpy(x).to(device)
        with torch.inference_mode():
            y = model(t)
        return y.float().cpu().numpy()

    t0 = time.time()
    out = _tiled_sr(data, valid, run_batch,
        tile=128, margin=int(params.get("margin", 16)), batch=max(1, int(params.get("batch_size", 16))))
    log("super-resolution finished after %.1f s" % (time.time() - t0))

    out *= scale   # back to the input's units
    names = _SEN2SR_NAMES.get(out.shape[0], ["Band %d" % (i + 1) for i in range(out.shape[0])])
    return out, names, float("nan")


run(predict)
)PY";

#endif // #ifndef HEADER_INCLUDED__dl_sen2sr_py_H
