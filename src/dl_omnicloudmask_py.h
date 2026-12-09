// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_omnicloudmask_py.h                               //
//                                                      //
//  Model part of the OmniCloudMask tool. Appended to   //
//  DL_Protocol_Script (dl_protocol_py.h).              //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_omnicloudmask_py_H
#define HEADER_INCLUDED__dl_omnicloudmask_py_H

static const char *DL_OCM_Script = R"PY(
# SPDX-License-Identifier: GPL-3.0-or-later

def predict(data, params):
    import numpy as np

    nbands, nrows, ncols = data.shape
    if nbands != 3:
        raise RuntimeError("OmniCloudMask needs 3 bands (red, green, NIR), got %d" % nbands)

    nodata = np.isnan(data).any(axis=0)
    data = np.nan_to_num(data, nan=0.0)   # OCM's no-data value is 0

    log("loading OmniCloudMask (the first run downloads the model weights)")
    import torch
    import omnicloudmask
    from omnicloudmask import predict_from_array
    log("omnicloudmask %s, torch %s, CUDA %s" % (
        getattr(omnicloudmask, "__version__", "?"), torch.__version__,
        "available" if torch.cuda.is_available() else "not available"))

    patch_size = int(params.get("patch_size", 1000))
    patch_overlap = int(params.get("patch_overlap", 300))
    if patch_size > min(nrows, ncols):   # small grids: one patch covers the shorter side
        patch_size = min(nrows, ncols)
        log("patch size reduced to %d (grid is only %d x %d)" % (patch_size, ncols, nrows))
    patch_overlap = min(patch_overlap, patch_size // 2)

    confidence = bool(params.get("confidence", False))

    kwargs = dict(
        patch_size=patch_size,
        patch_overlap=patch_overlap,
        batch_size=int(params.get("batch_size", 1)),
        inference_device=params.get("device") or None,
        inference_dtype=params.get("dtype", "fp32"),
        no_data_value=0,
        export_confidence=confidence,
        softmax_output=True,
    )
    if params.get("model_version"):
        kwargs["model_version"] = float(params["model_version"])

    progress(10)
    log("running inference on %d x %d cells" % (ncols, nrows))
    t0 = time.time()
    result = np.asarray(predict_from_array(data, **kwargs))
    log("inference finished after %.1f s" % (time.time() - t0))
    progress(95)

    if confidence:   # band 0: classes, bands 1-4: probabilities
        classes = np.argmax(result, axis=0).astype(np.float32)
        out = np.concatenate([classes[None], result.astype(np.float32)], axis=0)
        out[:, nodata] = np.nan
        return out, ["Cloud Mask", "Clear", "Thick Cloud", "Thin Cloud", "Cloud Shadow"], float("nan")

    out = result.reshape(1, nrows, ncols).astype(np.uint8)
    out[:, nodata] = 255
    return out, ["Cloud Mask"], 255


run(predict)
)PY";

#endif // #ifndef HEADER_INCLUDED__dl_omnicloudmask_py_H
