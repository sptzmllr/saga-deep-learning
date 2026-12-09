// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_delineate_anything_py.h                          //
//                                                      //
//  Model part of the Delineate Anything tool. Appended //
//  to DL_Protocol_Script (dl_protocol_py.h).           //
//                                                      //
//  Preprocessing follows the reference pipeline        //
//  (github.com/Lavreniuk/Delineate-Anything):          //
//  - per band 1st..99th percentile of valid, positive  //
//    values (DataAnalyser), linear to uint8, clipped   //
//  - 8 bit input is used as is                         //
//  - tiles of 512 px at 50 % overlap, bicubic          //
//    upscaling x2 for 4 m and finer (DataLoaderCached) //
//  - band order as given (RGB), HWC uint8 into         //
//    ultralytics, conf 0.15, retina_masks              //
//                                                      //
//  Not done here: mask smoothing, seam merging of      //
//  fields larger than half a tile, giant filter, LULC  //
//  masks, simplification. Each field is taken from the //
//  one tile whose core (inner half) holds its centroid.//
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_delineate_anything_py_H
#define HEADER_INCLUDED__dl_delineate_anything_py_H

static const char *DL_DelAny_Script = R"PY(
# SPDX-License-Identifier: GPL-3.0-or-later

_DELANY_MODELS = {   # Hugging Face repository, file
    "v2": ("MykolaL/DelineateAnything", "DelineateAnythingv2.pt"),
    "v1": ("MykolaL/DelineateAnything", "DelineateAnything.pt"),
    "s" : ("MykolaL/DelineateAnything", "DelineateAnything-S.pt"),
}

_MODEL_SIZE = 512   # model input, cells


def _scale_to_uint8(data, valid, params):
    import numpy as np

    lo, hi = params.get("min"), params.get("max")
    img = np.zeros(data.shape[1:] + (3,), np.uint8)

    for b in range(3):
        band = data[b]
        if lo is None or hi is None:
            z = band[valid & (band > 0)]
            if z.size == 0:
                raise RuntimeError("band %d has no valid positive values" % (b + 1))
            if z.size > 16000000:   # a sample is enough for percentiles
                z = z[::z.size // 16000000 + 1]
            b_lo, b_hi = (float(v) for v in np.percentile(z, (1, 99)))
        else:
            b_lo, b_hi = float(lo[b]), float(hi[b])
        log("band %d: %g .. %g -> 0 .. 255" % (b + 1, b_lo, b_hi))

        tmp = (band - b_lo) * (255.0 / max(b_hi - b_lo, 1e-12))
        np.nan_to_num(tmp, copy=False, nan=0.0)
        np.clip(tmp, 0, 255, out=tmp)
        img[:, :, b] = tmp.astype(np.uint8)

    img[~valid] = 0
    return img


def _origins(n, tile, step):
    o = [0]
    while o[-1] + tile < n:
        o.append(o[-1] + step)
    return o


def _core(k, origins, step, end):
    # with 50 % overlap the inner halves of all tiles cover the axis without gaps
    lo = 0 if k == 0 else origins[k] + step // 2
    hi = end if k == len(origins) - 1 else origins[k] + step // 2 + step
    return lo, hi


def predict(data, params):
    import numpy as np

    nbands, nrows, ncols = data.shape
    if nbands != 3:
        raise RuntimeError("Delineate Anything needs 3 bands (red, green, blue), got %d" % nbands)

    valid = ~np.isnan(data).any(axis=0)
    if not valid.any():
        raise RuntimeError("all input cells are NoData")

    img = _scale_to_uint8(data, valid, params)

    cellsize = float(params.get("cellsize") or 10.0)
    sr = int(params.get("super_resolution") or 0)
    if sr <= 0:
        sr = 2 if cellsize <= 4.0 else 1   # reference: auto, x2 for 4 m and finer
    tile = _MODEL_SIZE // sr
    step = tile // 2

    #-----------------------------------------------------
    log("loading Delineate Anything (the first run downloads the model weights)")
    os.environ.setdefault("YOLO_VERBOSE", "False")
    import cv2
    import torch
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO

    repo, filename = _DELANY_MODELS[params.get("model", "v2")]
    model = YOLO(hf_hub_download(repo, filename))

    device = params.get("device")
    if not device:
        mps = getattr(torch.backends, "mps", None)
        device = "cuda" if torch.cuda.is_available() else "mps" if mps and mps.is_available() else "cpu"
    half = device != "cpu"
    conf = float(params.get("confidence", 0.15))
    batch = max(1, int(params.get("batch_size", 8)))
    log("%s, torch %s, device %s%s" % (filename, torch.__version__, device, ", half precision" if half else ""))

    #-----------------------------------------------------
    ys, xs = _origins(nrows, tile, step), _origins(ncols, tile, step)
    py, px = ys[-1] + tile, xs[-1] + tile

    pimg = np.zeros((py, px, 3), np.uint8)
    pimg[:nrows, :ncols] = img
    del img
    pvalid = np.zeros((py, px), bool)
    pvalid[:nrows, :ncols] = valid

    tiles = []
    for iy, oy in enumerate(ys):
        for ix, ox in enumerate(xs):
            if pvalid[oy:oy + tile, ox:ox + tile].any():
                tiles.append((oy, ox, _core(iy, ys, step, py), _core(ix, xs, step, px)))

    log("%d tiles of %d x %d cells%s" % (len(tiles), tile, tile,
        ", upscaled x%d to %d x %d" % (sr, _MODEL_SIZE, _MODEL_SIZE) if sr > 1 else ""))
    progress(5)

    #-----------------------------------------------------
    labels = np.zeros((py, px), np.int32)
    score = np.zeros((py, px), np.float32)
    next_id = 1
    t0 = time.time()

    for i in range(0, len(tiles), batch):
        chunk = tiles[i:i + batch]
        images = []
        for oy, ox, _, _ in chunk:
            t = pimg[oy:oy + tile, ox:ox + tile]
            if tile != _MODEL_SIZE:
                t = cv2.resize(t, (_MODEL_SIZE, _MODEL_SIZE), interpolation=cv2.INTER_CUBIC)
            images.append(np.ascontiguousarray(t))

        results = model.predict(images, conf=conf, half=half, device=device, verbose=False, retina_masks=True)

        for (oy, ox, (y0, y1), (x0, x1)), r in zip(chunk, results):
            if r.masks is None or len(r.masks.data) == 0:
                continue
            masks = r.masks.data.cpu().numpy() > 0.5
            confs = r.boxes.conf.cpu().numpy()
            if masks.shape[1:] != (_MODEL_SIZE, _MODEL_SIZE):
                masks = np.stack([cv2.resize(m.astype(np.uint8), (_MODEL_SIZE, _MODEL_SIZE),
                    interpolation=cv2.INTER_NEAREST) > 0 for m in masks])
            if sr > 1:
                masks = masks[:, ::sr, ::sr]

            tv = pvalid[oy:oy + tile, ox:ox + tile]
            tl = labels[oy:oy + tile, ox:ox + tile]   # views into the global rasters
            ts = score [oy:oy + tile, ox:ox + tile]

            for m, c in zip(masks, confs):
                m &= tv
                yy, xx = np.nonzero(m)
                if yy.size == 0:
                    continue
                cy, cx = oy + yy.mean(), ox + xx.mean()
                if not (y0 <= cy < y1 and x0 <= cx < x1):
                    continue   # belongs to a neighbouring tile's core
                w = m & (ts < c)   # more confident fields keep their cells
                tl[w] = next_id
                ts[w] = c
                next_id += 1

        progress(5 + 90 * min(i + batch, len(tiles)) / len(tiles))

    log("inference finished after %.1f s" % (time.time() - t0))

    #-----------------------------------------------------
    labels = labels[:nrows, :ncols]
    score = score[:nrows, :ncols]

    min_area = float(params.get("min_area", 2500.0))
    min_cells = max(1, int(math.ceil(min_area / (cellsize * cellsize))))
    counts = np.bincount(labels.ravel())
    keep = counts >= min_cells
    keep[0] = False
    ids = (np.cumsum(keep) * keep).astype(np.int64)   # consecutive ids, 0 for dropped fields
    labels = ids[labels]
    nfields = int(keep.sum())
    log("%d fields, %d removed as smaller than %g m2 (%d cells)" % (
        nfields, int((counts[1:] > 0).sum()) - nfields, min_area, min_cells))
    if nfields >= 2 ** 24:
        log("warning: more than 16.7 million fields, ids are not exact in float32")

    out = np.empty((2, nrows, ncols), np.float32)
    out[0] = labels
    out[1] = np.where(labels > 0, score, np.nan)
    return out, ["Fields", "Confidence"], float("nan")


run(predict)
)PY";

#endif // #ifndef HEADER_INCLUDED__dl_delineate_anything_py_H
