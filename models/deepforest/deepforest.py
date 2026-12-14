# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 J. Spitzmueller

# Model part of the DeepForest tree crown detection tool.
# Appended to DL_Protocol_Script (dl_protocol.py).
#
# DeepForest's tree model (Weinstein et al., weecology/
# deepforest-tree, MIT) is a torchvision RetinaNet with a
# ResNet-50 FPN backbone and one class, so torchvision
# alone runs it, without the deepforest package. As in
# DeepForest's predict_tile(): RGB / 255, windows of 400
# cells with 5 % overlap, boxes of all windows merged
# with a non maximum suppression (IoU 0.4).
#
# Output: crown boxes as polygons (send_shapes()), with
# score and size, optionally the box centres as points
# and a raster of crown IDs.

def _df_model(params, torch, torchvision):
    from safetensors.torch import load_file

    model = torchvision.models.detection.retinanet_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=1,
        score_thresh=float(params.get("min_score") or 0.1),
        nms_thresh=0.05, detections_per_img=300, topk_candidates=1000)

    state = load_file(resource(params, "weights"))
    # weights of DeepForest < 2.0 are saved with their Lightning wrapper: "model." prefix
    state = {(k[6:] if k.startswith("model.") else k): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval()

def _df_windows(n, size, step):
    # window origins along one axis, the last one aligned to the end
    if n <= size:
        return [0]
    origins = list(range(0, n - size, step))
    origins.append(n - size)
    return origins

def predict(data, params):
    import numpy as np

    if data.shape[0] != 3:
        raise RuntimeError("DeepForest needs red, green and blue, got %d bands" % data.shape[0])

    # data is a Bands object (run(predict, tiles=True)): the input stays in
    # its own type, windows are converted to float32 one at a time
    valid = data.valid()
    if not valid.any():
        raise RuntimeError("all input cells are NoData")

    # 8 bit as is, or a given range stretched to 0..255; then / 255
    lo, hi = params.get("min"), params.get("max")
    stretch = lo is not None and hi is not None and float(hi) > float(lo)

    def window(y, x, size):
        img = data.tile(y, y + size, x, x + size)
        if stretch:
            img -= float(lo)
            img *= 255.0 / (float(hi) - float(lo))
        np.clip(img, 0, 255, out=img)
        img /= 255.0
        return np.nan_to_num(img, copy=False, nan=0.0)

    #-----------------------------------------------------
    log("loading the DeepForest tree model")
    import torch
    import torchvision

    model = _df_model(params, torch, torchvision)

    device = params.get("device")
    if not device:
        mps = getattr(torch.backends, "mps", None)
        device = "cuda" if torch.cuda.is_available() else "mps" if mps and mps.is_available() else "cpu"
    model.to(device)
    log("torch %s, torchvision %s, device %s" % (torch.__version__, torchvision.__version__, device))
    progress(5)

    #-----------------------------------------------------
    nch, nrows, ncols = data.shape
    size = max(64, int(params.get("patch_size") or 400))
    step = max(1, int(round(size * (1.0 - float(params.get("patch_overlap") or 0.05)))))
    batch = max(1, int(params.get("batch_size") or 1))

    windows = [(y, x) for y in _df_windows(nrows, size, step) for x in _df_windows(ncols, size, step)
               if valid[y:y + size, x:x + size].any()]
    log("%d windows of %d x %d cells, overlap %d" % (len(windows), size, size, size - step))

    boxes, scores = [], []
    t0 = time.time()
    for i in range(0, len(windows), batch):
        chunk = windows[i:i + batch]
        images = [torch.from_numpy(window(y, x, size)).to(device) for y, x in chunk]
        with torch.inference_mode():
            results = model(images)
        for (y, x), r in zip(chunk, results):
            b = r["boxes"].float().cpu().numpy()
            if len(b):
                b[:, [0, 2]] += x
                b[:, [1, 3]] += y
                boxes.append(b)
                scores.append(r["scores"].float().cpu().numpy())
        progress(5 + 85 * min(i + batch, len(windows)) / len(windows))
    log("inference finished after %.1f s" % (time.time() - t0))

    #-----------------------------------------------------
    # merge the windows' boxes, drop boxes centred in NoData
    if boxes:
        boxes, scores = np.concatenate(boxes), np.concatenate(scores)
        keep = torchvision.ops.nms(torch.from_numpy(boxes), torch.from_numpy(scores),
            float(params.get("iou") or 0.4)).numpy()
        boxes, scores = boxes[keep], scores[keep]
        cx = np.clip(((boxes[:, 0] + boxes[:, 2]) / 2).astype(int), 0, ncols - 1)
        cy = np.clip(((boxes[:, 1] + boxes[:, 3]) / 2).astype(int), 0, nrows - 1)
        inside = valid[cy, cx]
        boxes, scores = boxes[inside], scores[inside]
        order = np.argsort(-scores)   # IDs by descending score
        boxes, scores = boxes[order], scores[order]
    else:
        boxes, scores = np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    log("%d trees" % len(boxes))

    #-----------------------------------------------------
    cellsize = (params.get("georef") or {}).get("cellsize") or params.get("cellsize") or 1.0
    crowns, positions = [], []
    for n, ((x0, y0, x1, y1), s) in enumerate(zip(boxes, scores), 1):
        ax, ay = map_xy(params, x0, y0)
        bx, by = map_xy(params, x1, y1)
        w, h = (x1 - x0) * cellsize, (y1 - y0) * cellsize
        crowns.append((wkb_box(ax, by, bx, ay), n, s, w, h, w * h))
        if params.get("positions"):
            positions.append((wkb_point((ax + bx) / 2, (ay + by) / 2), n, s, (w + h) / 2))

    send_shapes("Tree Crowns", "polygon",
        [("ID", "int"), ("SCORE", "double"), ("WIDTH", "double"), ("HEIGHT", "double"), ("AREA", "double")], crowns)
    if params.get("positions"):
        send_shapes("Tree Positions", "point", [("ID", "int"), ("SCORE", "double"), ("DIAMETER", "double")], positions)
    progress(95)

    if not params.get("raster"):
        return None

    # crown IDs, where boxes overlap the higher score (lower ID) wins
    ids = np.full((nrows, ncols), np.nan, np.float32)
    for n in range(len(boxes), 0, -1):
        x0, y0, x1, y1 = boxes[n - 1]
        ids[int(round(y0)):int(round(y1)), int(round(x0)):int(round(x1))] = n
    ids[~valid] = np.nan
    return ids[None], ["Tree Crowns"], float("nan")

run(predict, tiles=True)
