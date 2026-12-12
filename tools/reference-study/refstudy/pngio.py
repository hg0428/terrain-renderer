"""Pure-python PNG decode/encode for the reference study.

Why this exists: the study may not download anything, and neither Pillow nor
numpy's image IO is available offline. Everything here uses only the standard
library plus numpy (which is already on the machine through uv's cache).

Supported input: non-interlaced PNG, bit depth 8, colour types 0 (grey),
2 (RGB), 4 (grey+alpha) and 6 (RGBA). Palette (3) and 16-bit input raise a
clear error because none of the 15 references use them; if that ever changes
the failure is loud, not silent. Decoded arrays are uint8 of shape (h, w, 3)
for RGB/RGBA (alpha dropped, recorded in meta) or (h, w, 1) for grey.

The vectorization notes matter for speed: filter 0/2 rows are pure numpy;
filter 1 (Sub) rows are exact with a wrapping cumsum; filters 3 (Average) and
4 (Paeth) are byte-sequential by the PNG spec and fall back to a tight python
loop. Decode is cached as .npy by the caller, so this cost is paid once.
"""

import struct
import zlib

import numpy as np

PNG_SIG = b"\x89PNG\r\n\x1a\n"

# colour type -> (channels, name)
_CT = {0: (1, "grey"), 2: (3, "rgb"), 4: (2, "grey+alpha"), 6: (4, "rgba")}


def read_header(path):
    """Return dict with width/height/bitdepth/colortype/interlace and tag flags."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:8] != PNG_SIG:
        raise ValueError(f"{path}: not a PNG")
    length, ctype = struct.unpack(">I4s", data[8:16])
    if ctype != b"IHDR":
        raise ValueError(f"{path}: first chunk is not IHDR")
    w, h, bd, ct, comp, filt, inter = struct.unpack(">IIBBBBB", data[16:29])
    pos = 8 + 8 + length + 4
    tags = {"icc": False, "srgb": False, "gama": False, "icc_name": None}
    idat = bytearray()
    while pos + 8 <= len(data):
        clen, cty = struct.unpack(">I4s", data[pos : pos + 8])
        body = data[pos + 8 : pos + 8 + clen]
        if cty == b"iCCP":
            tags["icc"] = True
            tags["icc_name"] = body.split(b"\x00")[0].decode("latin1", "replace")
        elif cty == b"sRGB":
            tags["srgb"] = True
        elif cty == b"gAMA":
            tags["gama"] = True
        elif cty == b"IDAT":
            idat += body
        pos += 8 + clen + 4
        if cty == b"IEND":
            break
    return {
        "width": w,
        "height": h,
        "bitdepth": bd,
        "colortype": ct,
        "interlace": inter,
        "tags": tags,
        "compressed": bytes(idat),
    }


def _paeth(a, b, c):
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode(path):
    """Decode a PNG to (uint8 array (h,w,channels), meta dict). Raises on unsupported."""
    hdr = read_header(path)
    if hdr["interlace"] != 0:
        raise ValueError(f"{path}: interlaced PNGs are unsupported (none of the references are)")
    if hdr["bitdepth"] != 8:
        raise ValueError(f"{path}: bit depth {hdr['bitdepth']} unsupported (references are all 8-bit)")
    if hdr["colortype"] not in _CT:
        raise ValueError(f"{path}: colour type {hdr['colortype']} unsupported (palette/16-bit not present in references)")
    ch, ctname = _CT[hdr["colortype"]]
    w, h = hdr["width"], hdr["height"]
    bpp = ch  # bytes per pixel at bit depth 8
    stride = w * bpp
    raw = zlib.decompress(hdr["compressed"])
    expected = (stride + 1) * h
    if len(raw) != expected:
        raise ValueError(f"{path}: decompressed length {len(raw)} != expected {expected}")

    out = np.empty((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    pos = 0
    seq_rows = 0
    for y in range(h):
        ftype = raw[pos]
        pos += 1
        row = np.frombuffer(raw[pos : pos + stride], dtype=np.uint8).copy()
        pos += stride
        if ftype == 0:
            recon = row
        elif ftype == 1:
            # Sub: recon[i] = filt[i] + recon[i-bpp] (mod 256). Exact with a wrapping
            # cumsum: reshape to (width, bpp) so axis 0 is the pixel index, cumsum per
            # byte lane in wider arithmetic, then wrap. mod-256 at the end equals
            # mod-256 at every step, so this is bit-exact, not approximate.
            lanes = row.reshape(-1, bpp).astype(np.uint16)
            recon = np.cumsum(lanes, axis=0).astype(np.uint8).reshape(-1)
        elif ftype == 2:
            recon = (row.astype(np.uint16) + prev.astype(np.uint16)).astype(np.uint8)
        elif ftype in (3, 4):
            seq_rows += 1
            recon = _unfilter_sequential(row, prev, bpp, ftype)
        else:
            raise ValueError(f"{path}: unknown filter type {ftype} on row {y}")
        out[y] = recon
        prev = recon
    arr = out.reshape(h, w, bpp)
    meta = {
        "width": w,
        "height": h,
        "channels": bpp,
        "colour_type": ctname,
        "sequential_filter_rows": seq_rows,
        "tags": hdr["tags"],
    }
    if bpp == 4:
        arr = arr[:, :, :3]
        meta["dropped_alpha"] = True
    elif bpp == 2:
        arr = arr[:, :, :1]
        meta["dropped_alpha"] = True
    return arr, meta


def _unfilter_sequential(row, prev, bpp, ftype):
    """Byte-sequential Average/Paeth reconstruction. Exact per the PNG spec."""
    n = row.shape[0]
    rec = bytearray(n)
    rb = row.tobytes()
    pb = prev.tobytes()
    if ftype == 3:
        for i in range(n):
            a = rec[i - bpp] if i >= bpp else 0
            b = pb[i]
            rec[i] = (rb[i] + ((a + b) >> 1)) & 0xFF
    else:
        for i in range(n):
            a = rec[i - bpp] if i >= bpp else 0
            b = pb[i]
            c = pb[i - bpp] if i >= bpp else 0
            rec[i] = (rb[i] + _paeth(a, b, c)) & 0xFF
    return np.frombuffer(bytes(rec), dtype=np.uint8)


def encode(path, arr):
    """Write a uint8 (h,w,3) or (h,w,1) array as a non-interlaced 8-bit PNG.

    Rows are emitted with filter type 2 (Up) except the first, which is cheap to
    compute and compresses well for photographic content while staying lossless.
    """
    h, w = arr.shape[:2]
    ch = arr.shape[2] if arr.ndim == 3 else 1
    ct = {1: 0, 3: 2}[ch]
    flat = arr.reshape(h, w * ch).astype(np.uint8)
    rows = bytearray()
    prev = np.zeros(w * ch, dtype=np.uint8)
    for y in range(h):
        row = flat[y]
        if y == 0:
            rows.append(0)
            rows += row.tobytes()
        else:
            diff = (row.astype(np.uint16) - prev.astype(np.uint16)).astype(np.uint8)
            # Up filtering is only a win once rows differ smoothly; always valid though.
            rows.append(2)
            rows += diff.tobytes()
        prev = row
    comp = zlib.compress(bytes(rows), 6)

    def chunk(name, body):
        return (
            struct.pack(">I", len(body))
            + name
            + body
            + struct.pack(">I", zlib.crc32(name + body) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, ct, 0, 0, 0)
    with open(path, "wb") as fh:
        fh.write(PNG_SIG)
        fh.write(chunk(b"IHDR", ihdr))
        fh.write(chunk(b"IDAT", comp))
        fh.write(chunk(b"IEND", b""))
