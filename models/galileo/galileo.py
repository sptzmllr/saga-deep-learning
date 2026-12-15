# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 J. Spitzmueller

# Model part of the Galileo embeddings tool.
# Appended to DL_Protocol_Script (dl_protocol.py).
#
# Galileo (Tseng et al. 2025, NASA Harvest, MIT) is a
# pretrained remote sensing encoder. It is used here pixel
# by pixel (patch size 1, as in the authors' embedding
# example): for each cell the time series of Sentinel-1 and
# Sentinel-2 monthly composites goes in, one token per time
# step and band group comes out (128 values for nano).
#
# Input as in the pretraining data: Sentinel-1 VV, VH in dB,
# Sentinel-2 B2 ... B12 as L1C digital numbers (0 to 10000),
# NDVI computed from B8 and B4, normalised with the
# statistics of the pretraining data (mean -/+ 2 std).
# Everything Galileo knows besides (weather, elevation, land
# cover, location) is masked. Missing values mask the tokens
# of their band group and time step.
#
# Output: per cell the mean of the unmasked tokens, over all
# time steps (one embedding for the whole series) and, if
# asked for, per time step. The band groups taken can be
# restricted to Sentinel-1 or Sentinel-2.
#
# Model code, configuration, weights and normalization
# statistics are resources (galileo.json): the code is
# Galileo's single_file_galileo.py at a fixed commit.

_GAL_S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

def _gal_module():
    import importlib.util
    path = resource(_gal_params, "code")
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("single_file_galileo", loader=None))
    with open(path, "rb") as f:
        exec(compile(f.read(), path, "exec"), module.__dict__)
    return module

def _gal_encoder(module, size, torch):
    with open(resource(_gal_params, size + "_config"), encoding="utf-8") as f:
        config = json.load(f)
    encoder = module.Encoder(**config["model"]["encoder"])
    state = torch.load(resource(_gal_params, size + "_encoder"), map_location="cpu", weights_only=True)
    # as Encoder.load_from_folder(): some checkpoints have an extra ".backbone" in their keys
    state = {k.replace(".backbone", ""): v for k, v in state.items()}
    encoder.load_state_dict(state)
    return encoder.eval(), config["model"]["encoder"]["embedding_size"]

def _gal_normalization(module, np):
    # shift and divisor per space-time band as Galileo's Normalizer(std=True):
    # (x - (mean - 2 std)) / (4 std), NDVI as it is
    with open(resource(_gal_params, "normalization"), encoding="utf-8") as f:
        stats = json.load(f)[str(len(module.SPACE_TIME_BANDS))]
    mean, std = np.array(stats["mean"], np.float32), np.array(stats["std"], np.float32)
    shift, div = mean - 2 * std, 4 * std
    i = module.SPACE_TIME_BANDS.index("NDVI")
    shift[i], div[i] = 0.0, 1.0
    return shift, div

_gal_params = {}

def predict(data, params):
    import numpy as np

    _gal_params.clear()
    _gal_params.update(params)

    T = int(params["timesteps"])
    s1 = bool(params.get("s1"))
    nbands, nrows, ncols = data.shape
    if nbands != T * (10 + (2 if s1 else 0)):
        raise RuntimeError("expected %d bands (%d time steps x %d), got %d"
                           % (T * (10 + (2 if s1 else 0)), T, 10 + (2 if s1 else 0), nbands))
    if T < 1 or T > 24:
        raise RuntimeError("Galileo takes 1 to 24 time steps, got %d" % T)

    import torch

    device = params.get("device")
    if not device:
        mps = getattr(torch.backends, "mps", None)
        device = "cuda" if torch.cuda.is_available() else "mps" if mps and mps.is_available() else "cpu"

    module = _gal_module()
    size = params.get("size") or "nano"
    encoder, D = _gal_encoder(module, size, torch)
    encoder = encoder.to(device)
    log("Galileo %s, %d dimensions, torch %s, device %s" % (size, D, torch.__version__, device))

    #-----------------------------------------------------
    # space-time input (cells, T, bands) in Galileo's band order: S1, S2, NDVI
    ST_BANDS = module.SPACE_TIME_BANDS
    groups = list(module.SPACE_TIME_BANDS_GROUPS_IDX.items())
    shift, div = _gal_normalization(module, np)

    s2 = data[:T * 10].reshape(T, 10, nrows, ncols)
    s1x = data[T * 10:].reshape(T, 2, nrows, ncols) if s1 else None

    valid = np.isfinite(s2).all(axis=1).any(axis=0)
    if s1x is not None:
        valid |= np.isfinite(s1x).all(axis=1).any(axis=0)
    cells = np.flatnonzero(valid.ravel())
    if cells.size == 0:
        raise RuntimeError("all input cells are NoData")
    log("%d cells with data, %d time steps, Sentinel-1 %s" % (cells.size, T, "yes" if s1 else "no"))

    # which band groups to average
    take = params.get("groups") or "all"
    use = np.array([(take == "all") or (take == "s1" and name == "S1") or (take == "s2" and name != "S1")
                    for name, _ in groups], bool)
    if take == "s1" and not s1:
        raise RuntimeError("Sentinel-1 tokens asked for, but no Sentinel-1 input")

    months = (int(params.get("start_month") or 1) - 1 + np.arange(T)) % 12
    per_time = bool(params.get("per_time"))

    total = np.full((D, nrows * ncols), np.nan, np.float32)
    timed = np.full((T, D, nrows * ncols), np.nan, np.float32) if per_time else None

    n_sp, n_t, n_st = len(module.SPACE_BANDS), len(module.TIME_BANDS), len(module.STATIC_BANDS)
    g_sp, g_t, g_st = len(module.SPACE_BAND_GROUPS_IDX), len(module.TIME_BAND_GROUPS_IDX), len(module.STATIC_BAND_GROUPS_IDX)

    i_vv, i_b2 = ST_BANDS.index("VV"), ST_BANDS.index("B2")
    i_b4, i_b8, i_ndvi = ST_BANDS.index("B4"), ST_BANDS.index("B8"), ST_BANDS.index("NDVI")

    batch = max(1, int(params.get("batch_size") or 1024))
    flat_s2 = s2.reshape(T, 10, -1)
    flat_s1 = s1x.reshape(T, 2, -1) if s1x is not None else None

    with torch.inference_mode():
        for start in range(0, cells.size, batch):
            idx = cells[start:start + batch]
            B = idx.size

            x = np.full((B, T, len(ST_BANDS)), np.nan, np.float32)
            x[:, :, i_b2:i_b2 + 10] = np.transpose(flat_s2[:, :, idx], (2, 0, 1))
            if flat_s1 is not None:
                x[:, :, i_vv:i_vv + 2] = np.transpose(flat_s1[:, :, idx], (2, 0, 1))
            with np.errstate(invalid="ignore", divide="ignore"):
                x[:, :, i_ndvi] = (x[:, :, i_b8] - x[:, :, i_b4]) / (x[:, :, i_b8] + x[:, :, i_b4])

            # a group is masked (1) where any of its bands is missing
            m = np.stack([~np.isfinite(x[:, :, g]).all(axis=-1) for _, g in groups], axis=-1).astype(np.float32)
            x = (x - shift) / div
            x[~np.isfinite(x)] = 0.0

            f = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
            out = encoder(
                f(x[:, None, None]),                                   # (B, 1, 1, T, bands)
                f(np.zeros((B, 1, 1, n_sp), np.float32)),
                f(np.zeros((B, T, n_t), np.float32)),
                f(np.zeros((B, n_st), np.float32)),
                f(m[:, None, None]),                                   # (B, 1, 1, T, groups)
                f(np.ones((B, 1, 1, g_sp), np.float32)),
                f(np.ones((B, T, g_t), np.float32)),
                f(np.ones((B, g_st), np.float32)),
                f(np.broadcast_to(months, (B, T)).astype(np.int64)),
                patch_size=1,
            )
            tokens = out[0][:, 0, 0].float().cpu().numpy()             # (B, T, groups, D)
            seen = (out[4][:, 0, 0].float().cpu().numpy() == 0) & use  # (B, T, groups)

            w = seen[..., None].astype(np.float32)
            with np.errstate(invalid="ignore", divide="ignore"):
                total[:, idx] = ((tokens * w).sum(axis=(1, 2)) / w.sum(axis=(1, 2))).T
                if timed is not None:
                    timed[:, :, idx] = np.transpose((tokens * w).sum(axis=2) / w.sum(axis=2), (1, 2, 0))

            progress(5 + 90 * min(cells.size, start + B) / cells.size)

    result = total.reshape(D, nrows, ncols)
    names = ["E%03d" % (d + 1) for d in range(D)]
    if timed is not None:
        result = np.concatenate([result, timed.reshape(T * D, nrows, ncols)])
        names += ["T%02d E%03d" % (t + 1, d + 1) for t in range(T) for d in range(D)]
    return result, names, float("nan")

run(predict)
