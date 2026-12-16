"""Measure short source holds from the existing shot detection decode."""
import hashlib
import os
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageChops


def _same(a, b, blocks):
    delta = ImageChops.difference(a, b)
    # Check the whole plane, local blocks and isolated moving edges. A static
    # background cannot outvote one moving wrist, or a change in colour alone.
    if delta.getextrema()[1] > 15:
        return False
    error = sum(i * n for i, n in enumerate(delta.histogram()))
    return (error <= .4 * a.width * a.height
            and delta.resize(blocks, Image.Resampling.BOX).getextrema()[1] <= 3)


def measure(raw, size, count, cuts):
    w, h = size
    area = w * h
    stride = area * 3 // 2
    if len(raw) != count * stride:
        return
    blocks = max(1, w // 5), max(1, h // 5)
    chroma = max(1, w // 10), 2 * max(1, h // 10)
    def similar(a, b):
        return _same(a[0], b[0], blocks) and _same(a[1], b[1], chroma)

    start = prior = first = None
    stable = True
    runs, planes = [], bytearray()
    for index in range(count):
        offset = index * stride
        y = raw[offset:offset + area]
        planes.extend(y)
        current = (Image.frombytes('L', size, y),
                   Image.frombytes('L', (w // 2, h), raw[offset + area:offset + stride]))
        if prior and index + 1 not in cuts and similar(prior, current):
            if start is None:
                start, first, stable = index, prior, True
            elif stable and not similar(first, current):
                # A small displacement can be invisible between neighbours.
                # Reject the entire drifting run, including its prefix.
                stable = False
        else:
            if start is not None and stable:
                runs.append([start, index])
            start = first = None
        prior = current
    if start is not None and stable:
        runs.append([start, count])
    return runs, planes


def scan(source, stream, timeline):
    """Keep the cut detector's original scale. Send scores and pixels on separate pipes."""
    width, height = timeline['display_size']
    w, h = size = tuple(max(2, 2 * round(80 * x / max(width, height))) for x in (width, height))
    filters = (r"scale=320:-2,scdet,metadata=mode=print:key=lavfi.scd.score:file='pipe\:2',"
               f"scale={w}:{h}:flags=area:out_range=full,format=yuv420p")
    result = subprocess.run([os.getenv('FILM_WORKER_FFMPEG') or 'ffmpeg', '-nostdin', '-loglevel', 'error',
                             '-i', str(source), '-map', f'0:{stream}', '-an', '-sn', '-dn', '-vf', filters,
                             '-fps_mode', 'passthrough', '-threads', '1', '-c:v', 'rawvideo', '-f', 'rawvideo', '-'],
                            capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    hits = re.findall(rb'frame:(\d+)[^\n]*\nlavfi\.scd\.score=([\d.]+)', result.stderr)
    if not result.returncode and [int(n) for n, _ in hits] == list(range(len(timeline['pts']))):
        return [float(value) for _, value in hits], result.stdout, size


def record(raw, size, timeline, cuts, intake):
    data = measure(raw, size, len(timeline['pts']), set(cuts))
    if data is None:
        return
    runs, planes = data
    evidence = dict(source_sha256=timeline['source_sha256'], runs=runs)
    # Small luma planes are used for transitions between successive short
    # holds. Avoid writing them for ordinary continuous footage.
    if sum(b - a <= 4 for a, b in runs) >= 2:
        location = Path(intake) / 'source-luma.bin'
        pending = location.with_suffix('.tmp')
        pending.write_bytes(planes)
        pending.replace(location)
        evidence.update(size=size, sha256=hashlib.sha256(planes).hexdigest())
    return evidence
