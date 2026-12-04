#!/usr/bin/env bash
# Capture a dedicated X11 window that displays a real, already-recorded transcript.
source "$(dirname "$0")/common.sh"
transcript="${1:?Select a transcript}"
target="${2:?Select a destination PNG}"
title='MONAI Deploy execution transcript'
xmessage -title "$title" -geometry 1050x350+30+30 -buttons Close -file "$transcript" &
viewer=$!
trap 'kill "$viewer" 2>/dev/null || true' EXIT
for attempt in {1..20}; do
    if xwininfo -name "$title" > "$directory/screenshot-window.txt" 2>/dev/null; then break; fi
    sleep 0.2
done
sleep 0.4
python - "$directory/screenshot-window.txt" "$target" <<'PY'
import ctypes
import re
import sys
from pathlib import Path

from PIL import Image


class XImage(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int), ("height", ctypes.c_int), ("xoffset", ctypes.c_int),
        ("format", ctypes.c_int), ("data", ctypes.c_void_p),
        ("byte_order", ctypes.c_int), ("bitmap_unit", ctypes.c_int),
        ("bitmap_bit_order", ctypes.c_int), ("bitmap_pad", ctypes.c_int),
        ("depth", ctypes.c_int), ("bytes_per_line", ctypes.c_int), ("bits_per_pixel", ctypes.c_int),
    ]


window = Path(sys.argv[1]).read_text()
window_id = int(re.search(r"Window id: (0x[0-9a-f]+)", window).group(1), 16)
width, height = (int(re.search(rf"{label}:\s+(\d+)", window).group(1)) for label in ("Width", "Height"))
x11 = ctypes.CDLL("libX11.so.6")
x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
x11.XOpenDisplay.restype = ctypes.c_void_p
x11.XGetImage.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_int,
                         ctypes.c_uint, ctypes.c_uint, ctypes.c_ulong, ctypes.c_int]
x11.XGetImage.restype = ctypes.POINTER(XImage)
x11.XDestroyImage.argtypes = [ctypes.POINTER(XImage)]
x11.XCloseDisplay.argtypes = [ctypes.c_void_p]

display = x11.XOpenDisplay(None)
if not display:
    raise SystemExit("Cannot open the X11 display.")
capture = x11.XGetImage(display, window_id, 0, 0, width, height, ctypes.c_ulong(-1).value, 2)
if not capture or capture.contents.bits_per_pixel != 32 or capture.contents.byte_order != 0:
    raise SystemExit("The X11 window did not return an RGB-compatible image.")
pixels = capture.contents
image = Image.frombytes("RGB", (width, height), ctypes.string_at(pixels.data, pixels.bytes_per_line * height),
                        "raw", "BGRX", pixels.bytes_per_line, 1)
image.save(sys.argv[2])
x11.XDestroyImage(capture)
x11.XCloseDisplay(display)
PY
