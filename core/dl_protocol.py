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
#       #         and 'georef'
#       return array, names, nodata
#
# and end with 'run(predict)'. 'array' is (bands,
# rows, cols) or (rows, cols), rows and cols may be
# the input's times the same integer (super-res.),
# of uint8, int16, uint16,
# int32, float32 or float64, 'names' a list of band
# names, 'nodata' a number, float("nan") or None.
# predict() may return None if it sent its results
# with send_shapes() only.
# log(text) and progress(percent) may be used.
#
# With 'run(predict, tiles=True)' data is a Bands
# object instead: the input in its own data types,
# converted to float32 only where asked for, e.g.
#   data.shape                      (bands, rows, cols)
#   data.tile(y0, y1, x0, x1)       float32, NaN = NoData
#   data.valid()                    bool, all bands valid
#   data.array()                    float32, everything
# Scripts that work in windows need far less memory
# this way (a 8 bit image stays 8 bit).
#
# Frames: [1 byte type][uint64 little endian][payload]
# in : H (request JSON), then
#      protocol 2: one D per band, in the type given
#                  in the request's "bands"
#      protocol 1: one D, float32 (bands, rows, cols)
# out: L (log), P (progress), E (error), V (vector
#      layer), H (result header), D (result data)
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

#-----------------------------------------------------
# Vector results ('V' frames): a layer of shapes with attributes, sent from
# within predict(). Geometries are WKB in map coordinates, see map_xy().

def map_xy(params, col, row):
    # map coordinates of a position in cells (col, row: 0, 0 is the upper left
    # corner of the upper left cell, row 0 is north), from the request's georef
    g = params.get("georef") or {}
    if not g:
        raise RuntimeError("the request has no georeference")
    return g["x_min"] + col * g["cellsize"], g["y_max"] - row * g["cellsize"]

def wkb_point(x, y):
    return struct.pack("<BIdd", 1, 1, float(x), float(y))

def wkb_polygon(*rings):
    # rings: sequences of (x, y), closed automatically
    out = [struct.pack("<BII", 1, 3, len(rings))]
    for ring in rings:
        ring = [(float(x), float(y)) for x, y in ring]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        out.append(struct.pack("<I", len(ring)))
        out.append(b"".join(struct.pack("<dd", x, y) for x, y in ring))
    return b"".join(out)

def wkb_box(x0, y0, x1, y1):
    return wkb_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

def send_shapes(name, geometry, fields, records):
    # geometry: "point", "line" or "polygon"
    # fields  : [(name, "int" | "double" | "string"), ...]
    # records : [(wkb, value, ...), ...] with one value per field
    header = json.dumps({"name": name, "type": geometry,
        "fields": [{"name": n, "type": t} for n, t in fields]}).encode("utf-8")
    parts = [struct.pack("<I", len(header)), header]
    for record in records:
        wkb = record[0]
        parts.append(struct.pack("<I", len(wkb)))
        parts.append(wkb)
        for (n, t), v in zip(fields, record[1:]):
            if t == "int":
                parts.append(struct.pack("<q", int(v)))
            elif t == "double":
                parts.append(struct.pack("<d", float("nan") if v is None else float(v)))
            else:
                b = str(v).encode("utf-8")
                parts.append(struct.pack("<I", len(b)))
                parts.append(b)
    send("V", b"".join(parts))

#-----------------------------------------------------
# Input bands (protocol 2): each band in its own data type, row 0 = north,
# raw values. 'info' per band: dtype, nodata ([lo, hi] of raw values or None,
# NaN is always NoData), scale and offset (value = raw * scale + offset).

class Bands:
    def __init__(self, raw, info):
        self._raw, self._info = list(raw), list(info)
        self.shape = (len(self._raw),) + tuple(self._raw[0].shape)

    def __len__(self):
        return self.shape[0]

    def raw(self, b):
        # band b as sent, read only: native type, no scaling, NoData not masked
        return self._raw[b]

    def info(self, b):
        return dict(self._info[b])

    def _nodata(self, b, a):
        import numpy as np
        mask = np.isnan(a) if a.dtype.kind == "f" else None
        nd = self._info[b].get("nodata")
        if nd is not None:
            m = (a >= nd[0]) & (a <= nd[1])
            mask = m if mask is None else mask | m
        return mask

    def _convert(self, b, a, out):
        out[...] = a
        scale, offset = float(self._info[b].get("scale", 1)), float(self._info[b].get("offset", 0))
        if scale != 1.0:
            out *= scale
        if offset != 0.0:
            out += offset
        mask = self._nodata(b, a)
        if mask is not None:
            out[mask] = float("nan")

    def tile(self, y0, y1, x0, x1, bands=None, out=None):
        # float32 (len(bands), rows, cols) of the window [y0:y1, x0:x1],
        # NoData = NaN, scale and offset applied; out may be given to reuse
        import numpy as np
        bands = range(len(self)) if bands is None else list(bands)
        if out is None:
            h = len(range(*slice(y0, y1).indices(self.shape[1])))
            w = len(range(*slice(x0, x1).indices(self.shape[2])))
            out = np.empty((len(bands), h, w), np.float32)
        for i, b in enumerate(bands):
            self._convert(b, self._raw[b][y0:y1, x0:x1], out[i])
        return out

    def band(self, b):
        return self.tile(0, self.shape[1], 0, self.shape[2], [b])[0]

    def valid(self, y0=0, y1=None, x0=0, x1=None):
        # bool (rows, cols): True where no band is NoData
        import numpy as np
        y1 = self.shape[1] if y1 is None else y1
        x1 = self.shape[2] if x1 is None else x1
        ok = np.ones((len(range(*slice(y0, y1).indices(self.shape[1]))),
                      len(range(*slice(x0, x1).indices(self.shape[2])))), bool)
        for b in range(len(self)):
            mask = self._nodata(b, self._raw[b][y0:y1, x0:x1])
            if mask is not None:
                ok &= ~mask
        return ok

    def array(self, release=False):
        # float32 (bands, rows, cols) of everything. release: drop each native
        # band once converted (less memory, the object is unusable afterwards)
        import numpy as np
        out = np.empty(self.shape, np.float32)
        for b in range(len(self)):
            self._convert(b, self._raw[b], out[b])
            if release:
                self._raw[b] = None
        return out

def _read_bands(request, nbands, nrows, ncols):
    import numpy as np
    if int(request.get("version", 1)) < 2:
        kind, raw = _read_frame()
        if kind != "D":
            raise RuntimeError("expected data frame, got frame '%s'" % kind)
        data = np.frombuffer(raw, dtype="<f4").reshape(nbands, nrows, ncols)
        return data, None
    info = request.get("bands") or []
    if len(info) != nbands:
        raise RuntimeError("request describes %d bands, shape says %d" % (len(info), nbands))
    raw = []
    for b in range(nbands):
        kind, buf = _read_frame()
        if kind != "D":
            raise RuntimeError("expected data frame of band %d, got frame '%s'" % (b + 1, kind))
        dtype = np.dtype(info[b]["dtype"]).newbyteorder("<")
        if len(buf) != nrows * ncols * dtype.itemsize:
            raise RuntimeError("band %d: %d bytes, expected %d" % (b + 1, len(buf), nrows * ncols * dtype.itemsize))
        raw.append(np.frombuffer(buf, dtype=dtype).reshape(nrows, ncols))
    return None, Bands(raw, info)

def run(predict, tiles=False):
    try:
        kind, raw = _read_frame()
        if kind != "H":
            raise RuntimeError("expected request header, got frame '%s'" % kind)
        request = json.loads(raw.decode("utf-8"))
        nbands, nrows, ncols = request["shape"]
        params = dict(request.get("params") or {})
        params.setdefault("cellsize", request.get("cellsize"))
        params.setdefault("georef", request.get("georef"))

        import numpy as np

        array, bands = _read_bands(request, nbands, nrows, ncols)

        # input is complete, from here on we may talk
        threading.Thread(target=_heartbeat, daemon=True).start()
        progress(1)

        if tiles:     # Bands object, converted on demand
            data = bands if bands is not None else Bands(array, [{"dtype": "float32"}] * nbands)
        else:         # float32 array, as in protocol 1
            data = array if bands is None else bands.array(release=True)
        del array, bands

        result = predict(data, params)
        del data

        if result is None:   # vector results only (send_shapes()), no raster
            progress(100)
            send("H", "shape 0 %d %d\ndtype float32\n" % (nrows, ncols))
            send("D", b"")
            return

        out, names, nodata = result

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
