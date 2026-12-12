# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 J. Spitzmueller

# Python side of the saga-deep-learning protocol,
# shared by all
# tools with an embedded model script. The tool's
# script is appended to this one and has to define
#
#   def predict(data, params):
#       # data  : float32 (bands, rows, cols),
#       #         row 0 = north, NaN = NoData
#       # params: dict from the tool, plus 'cellsize'
#       return array, names, nodata
#
# and end with 'run(predict)'. 'array' is (bands,
# rows, cols) or (rows, cols), rows and cols may be
# the input's times the same integer (super-res.),
# of uint8, int16, uint16,
# int32, float32 or float64, 'names' a list of band
# names, 'nodata' a number, float("nan") or None.
# log(text) and progress(percent) may be used.
#
# Frames: [1 byte type][uint64 little endian][payload]
# in : H (request JSON), D (float32 data)
# out: L (log), P (progress), E (error),
#      H (result header), D (result data)
#

import json, math, os, struct, sys, threading, time, traceback

# Frames go to the real stdout. Everything else that wants to print
# (print, tqdm, warnings, C libraries) is sent to stderr instead.
if os.name == "nt":
    import msvcrt
    msvcrt.setmode(0, os.O_BINARY)
    msvcrt.setmode(1, os.O_BINARY)

_OUT = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
sys.stdout = sys.stderr
_IN = sys.stdin.buffer
_LOCK = threading.Lock()
_PROGRESS = [0.0]
_DTYPES = ("uint8", "int16", "uint16", "int32", "float32", "float64")

def send(kind, payload=b""):
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    with _LOCK:
        _OUT.write(kind.encode("ascii") + struct.pack("<Q", len(payload)))
        _OUT.write(payload)
        _OUT.flush()

def log(text):
    send("L", str(text))

def progress(percent):
    _PROGRESS[0] = float(percent)
    send("P", "%.1f" % _PROGRESS[0])

def _cache_dir(*parts):
    # where tools keep downloaded models or code: $SAGA_DEEP_LEARNING_CACHE, else the user's cache
    if os.environ.get("SAGA_DEEP_LEARNING_CACHE"):
        base = os.environ["SAGA_DEEP_LEARNING_CACHE"]
    elif os.name == "nt":
        base = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "saga-deep-learning")
    else:
        base = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "saga-deep-learning")
    return os.path.join(base, *parts)

def resource(params, name):
    # Local path of a file described in the tool's model JSON ("resources"),
    # the tool passes url and sha256 in params["resources"][name]. Downloaded
    # once, cached by checksum and verified on every use; a mismatch removes
    # the cached file. Without a sha256 the file is used unverified.
    import hashlib
    import urllib.parse
    import urllib.request

    res = (params.get("resources") or {}).get(name)
    if not res or not res.get("url"):
        raise RuntimeError("resource '%s' is not described by the tool" % name)

    url = res["url"]
    sha256 = (res.get("sha256") or "").lower()
    key = sha256[:16] or "url-" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    path = _cache_dir("resources", key, os.path.basename(urllib.parse.urlparse(url).path) or name)

    if not os.path.exists(path):
        log("downloading %s" % url)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response, open(path + ".part", "wb") as f:
            total, done, step = int(response.headers.get("Content-Length") or 0), 0, 100 << 20
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total > step and done // step != (done - len(chunk)) // step:   # every 100 MB
                    log("  %d of %d MB" % (done >> 20, total >> 20))
        os.replace(path + ".part", path)

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)

    if not sha256:   # log it, so it can be added to the model description
        log("warning: resource '%s' has no checksum, not verified (sha256 %s)" % (name, digest.hexdigest()))
        return path

    if digest.hexdigest() != sha256:
        os.remove(path)   # the next run downloads again
        raise RuntimeError("checksum mismatch for resource '%s' (%s): got %s, expected %s; the cached file was removed"
            % (name, url, digest.hexdigest(), sha256))
    return path

def _heartbeat():
    # SAGA can only cancel when a frame arrives, so keep sending
    # the current progress while the model is busy
    while True:
        time.sleep(1.0)
        try:
            send("P", "%.1f" % _PROGRESS[0])
        except Exception:
            return

def _read_exact(n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = _IN.readinto(view[got:])
        if not k:
            raise EOFError("input ended after %d of %d bytes" % (got, n))
        got += k
    return buf

def _read_frame():
    head = _read_exact(9)
    return chr(head[0]), _read_exact(struct.unpack("<Q", bytes(head[1:]))[0])

def run(predict):
    try:
        kind, raw = _read_frame()
        if kind != "H":
            raise RuntimeError("expected request header, got frame '%s'" % kind)
        request = json.loads(raw.decode("utf-8"))
        nbands, nrows, ncols = request["shape"]
        params = dict(request.get("params") or {})
        params.setdefault("cellsize", request.get("cellsize"))

        kind, raw = _read_frame()
        if kind != "D":
            raise RuntimeError("expected data frame, got frame '%s'" % kind)

        # input is complete, from here on we may talk
        threading.Thread(target=_heartbeat, daemon=True).start()
        progress(1)

        import numpy as np

        data = np.frombuffer(raw, dtype="<f4").reshape(nbands, nrows, ncols)
        del raw

        out, names, nodata = predict(data, params)
        del data

        out = np.asarray(out)
        if out.ndim == 2:
            out = out[None]
        # same grid, or a finer one: rows and columns times the same integer
        f = out.shape[1] // nrows if out.ndim == 3 else 0
        if out.ndim != 3 or f < 1 or out.shape[1:] != (nrows * f, ncols * f):
            raise RuntimeError("predict() returned shape %s, expected (bands, %d, %d) or an integer multiple" % (out.shape, nrows, ncols))
        if out.dtype.name not in _DTYPES:
            out = out.astype(np.float32)

        header = "shape %d %d %d\ndtype %s\n" % (out.shape[0], out.shape[1], out.shape[2], out.dtype.name)
        if nodata is not None:
            header += "nodata %s\n" % ("nan" if isinstance(nodata, float) and math.isnan(nodata) else repr(nodata))
        header += "".join("name %s\n" % name for name in (names or []))

        progress(100)
        send("H", header)
        send("D", memoryview(np.ascontiguousarray(out)).cast("B"))

    except BaseException as e:
        try:
            send("E", "".join(traceback.format_exception(type(e), e, e.__traceback__)))
        except Exception:
            pass
        sys.exit(1)
