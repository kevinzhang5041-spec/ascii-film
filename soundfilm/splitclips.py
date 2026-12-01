"""Long videos cut into pieces, each one a clip of its own in the pools.

A video longer than clips.split.longer_than seconds in images/inbox, bright, texture or dark (however it got
there: Add..., a drop, the Photos import, a copy in Finder) is cut into pieces of about clips.split.seconds
each, in the same folder: IMG_1234_p01.MOV, IMG_1234_p02.MOV ... Each piece is a clip like any other: the
sorter suggests a pool for it, it can go to its own pool, and it takes its own share of the cuts. A walk that
goes from sky to undergrowth ends up in bright and in dark instead of being one clip in one pool.

Where it cuts: always on a hard cut in the video (an edited video); otherwise about every `seconds`, moved to
where the picture changes most within a quarter of a piece either way. A piece starts on a keyframe when one
is close enough (iPhone videos have one every second), so the pieces are stream copies: nothing re-encoded,
no quality lost, a second or two for a long video. Only when a hard cut falls between keyframes, or the
keyframes are too far apart, is the video re-encoded (H.264, or 10-bit HEVC for HDR) so the pieces start
exactly where they should. Either way the pieces together hold every frame of the video exactly once; that's
checked before anything moves.

The original moves to .work/split/<stamp>/ (never deleted), and .work/split/index.json remembers what came
from it, so adding the same video again is refused instead of making a second set of pieces. Hand crops and
sets carry over from the original to every piece. A clip's sound is never used, so the pieces have none, and
they carry no metadata (no location).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np

import ascii_film as af

from . import clips, photos, score

SMALL = (48, 27)        # analysis frame size (a portrait clip is squeezed; that doesn't matter for change)
CUT_ABS = 18.0          # a hard cut changes the mean grey level (0-255) by at least this...
CUT_RATIO = 3.0         # ...and by this many times more than any frame within 2 either side of it
MIN_SCENE = 1.0         # seconds: a scene shorter than this (a flash of something else) joins the next one
SETTLE = 3.0            # seconds a file must stay the same size before it's cut (a copy still coming in)
FOLDERS = ("inbox",) + score.POOLS
FORMATS = {".mov": "mov", ".mp4": "mp4", ".m4v": "mp4", ".mkv": "matroska", ".webm": "webm"}

_checked: dict = {}     # (path, size, mtime_ns) -> why it stays whole (one piece, unreadable)
_seen: dict = {}        # path -> ((size, mtime_ns), first seen): waiting for a copy to finish


def settings(cfg: dict) -> dict:
    return cfg["clips"]["split"]


def _sig(p: Path) -> tuple:
    st = p.stat()
    return (str(p), st.st_size, st.st_mtime_ns)


def candidates(root: Path, cfg: dict, settle: float = SETTLE) -> list[Path]:
    """Videos in the inbox and the pools longer than clips.split.longer_than, not yet cut."""
    s = settings(cfg)
    if not s["enabled"]:
        return []
    out, now = [], time.time()
    for where in FOLDERS:
        for p in photos.photos_in(photos.folder(root, cfg, where)):
            if not clips.is_clip(p):
                continue
            try:
                sig = _sig(p)
            except OSError:
                continue
            if sig in _checked:
                continue
            if settle:
                first = _seen.get(sig[0])
                if first is None or first[0] != sig[1:]:
                    _seen[sig[0]] = (sig[1:], now)
                    continue
                if now - first[1] < settle:
                    continue
            try:
                dur = clips.info(p).duration
            except (RuntimeError, OSError) as e:
                _checked[sig] = f"can't read it ({e})"
                continue
            if dur > float(s["longer_than"]):
                out.append(p)
    return out


# --------------------------------------------------------------------------- where to cut

def _keyframes(path: Path) -> np.ndarray:
    """Presentation times (s) of the video's keyframes, from the packets alone (nothing decoded)."""
    r = subprocess.run([af.tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "packet=pts_time,flags", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ffprobe couldn't list {path.name}'s keyframes: {r.stderr.strip()[-300:]}")
    ts = []
    for line in r.stdout.splitlines():
        t, _, flags = line.partition(",")
        if "K" in flags and t not in ("", "N/A"):
            ts.append(float(t))
    return np.array(sorted(ts))


def _small(info: af.MediaInfo, F: int) -> np.ndarray:
    """Every frame at F fps as a tiny grey picture: (N, 27, 48) float32."""
    W, H = SMALL
    # passthrough: frame 0 is the first video frame; by default ffmpeg pads a video that starts after its
    # sound with copies of the first frame, which would put every cut late by that gap
    r = subprocess.run([af.tool("ffmpeg"), "-v", "error", "-nostdin", *af.hwdec_args(), "-i", info.path,
                        "-an", "-sn", "-dn", "-vf", f"fps={F},scale={W}:{H}:flags=area,format=gray",
                        "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"], capture_output=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg couldn't read {Path(info.path).name}: {r.stderr.decode(errors='replace')[-300:]}")
    g = np.frombuffer(r.stdout, np.uint8)
    return g[:len(g) // (W * H) * W * H].reshape(-1, H, W).astype(np.float32)


def hard_cuts(g: np.ndarray) -> list[int]:
    """Frames that start a new shot: a sudden change, alone (a flash changes twice in a row; a whip pan keeps
    changing), so continuous iPhone footage has none."""
    d = np.zeros(len(g), np.float32)
    if len(g) > 1:
        d[1:] = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))
    out = []
    for i in range(1, len(g)):
        near = np.concatenate([d[max(1, i - 2):i], d[i + 1:i + 3]])
        if d[i] >= CUT_ABS and d[i] >= CUT_RATIO * (near.max() if len(near) else 0.0):
            out.append(i)
    return out


def novelty(g: np.ndarray, w: int) -> np.ndarray:
    """How different the w frames after each frame are from the w frames before it (on a 16 x 9 grid)."""
    n = len(g)
    b = g.reshape(n, 9, 3, 16, 3).mean(axis=(2, 4))
    cs = np.concatenate([np.zeros((1, 9, 16), np.float64), np.cumsum(b, axis=0, dtype=np.float64)])
    out = np.zeros(n, np.float32)
    if n > 2 * w:
        i = np.arange(w, n - w + 1)
        left = (cs[i] - cs[i - w]) / w
        right = (cs[i + w] - cs[i]) / w
        out[w:n - w + 1] = np.abs(left - right).mean(axis=(1, 2))
    return out


def plan(path: Path, cfg: dict, force: bool = False) -> dict:
    """Where to cut one video: {'starts': [piece start times, s, from the video's start], 'mode': 'copy' |
    'encode', 'duration', 'cuts': hard cuts found}. One start (0.0) means it stays whole."""
    s = settings(cfg)
    info = clips.info(path)
    dur = float(info.duration)
    F = int(min(60, max(1, round(info.fps or 30))))
    g = _small(info, F)
    n = len(g)
    piece = max(1, int(round(float(s["seconds"]) * F)))
    if n < 2 or (not force and dur <= float(s["longer_than"])):
        return {"starts": [0.0], "mode": "copy", "duration": dur, "cuts": 0}

    edges = [0] + hard_cuts(g) + [n]                    # scene j is frames [edges[j], edges[j + 1])
    short = int(round(MIN_SCENE * F))
    j = 0
    while len(edges) > 2 and j < len(edges) - 1:        # a scene too short to be worth a clip joins the next
        if edges[j + 1] - edges[j] < short:
            edges.pop(j + 1 if j + 1 < len(edges) - 1 else j)   # (the last one joins the one before)
            continue
        j += 1
    hard = edges[1:-1]
    nov = novelty(g, max(1, F // 2))

    v0 = float(info.extra.get("start_time") or 0.0)
    keys = _keyframes(path) - v0                        # keyframe times from the first frame
    key_frames = np.round(keys * F).astype(int)

    def boundaries(on_keys: bool):
        """Frame numbers to start pieces at, or None if keyframes can't serve."""
        out = []
        for a, b in zip(edges[:-1], edges[1:]):
            if a > 0:
                if on_keys and not np.any(np.abs(keys - a / F) <= 0.5 / F):
                    return None
                out.append(a)
            k = max(1, int(round((b - a) / piece)))
            for j in range(1, k):
                ideal = a + j * (b - a) / k
                lo, hi = int(np.ceil(ideal - (b - a) / k / 4)), int(np.floor(ideal + (b - a) / k / 4))
                lo, hi = max(lo, a + 1), min(hi, b - 1)
                if on_keys:
                    cand = key_frames[(key_frames >= lo) & (key_frames <= hi)]
                    if not len(cand):
                        return None
                else:
                    cand = np.arange(lo, hi + 1)
                out.append(int(cand[np.argmax(nov[np.clip(cand, 0, n - 1)])]))
        return sorted(set(out))

    starts = boundaries(True)
    mode = "copy"
    if starts is None:
        starts, mode = boundaries(False), "encode"
    if mode == "copy":                                  # start exactly on the keyframe's own time
        times = [float(keys[np.argmin(np.abs(keys - f / F))]) for f in starts]
    else:
        times = [f / F for f in starts]
    return {"starts": [0.0] + times, "mode": mode, "duration": dur, "cuts": len(hard), "fps": F}


# --------------------------------------------------------------------------- cutting

def _packets(path: Path) -> int:
    """Frames stored in the video (one packet each), without decoding."""
    r = subprocess.run([af.tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_packets",
                        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip().split(",")[0])
    except ValueError:
        raise RuntimeError(f"couldn't count the frames of {path.name}: {r.stderr.strip()[-300:]}")


def _decoded(path: Path) -> int:
    """Frames a player actually gets out of the file. A piece that starts on an open-GOP keyframe (HEVC CRA)
    loses the frames after it that lean on the previous GOP; counting packets wouldn't notice."""
    r = subprocess.run([af.tool("ffmpeg"), "-v", "error", "-nostdin", "-nostats", *af.hwdec_args(), "-i", str(path),
                        "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "null", "-", "-progress", "pipe:1"],
                       capture_output=True, text=True)
    frames = [ln.split("=", 1)[1] for ln in r.stdout.splitlines() if ln.startswith("frame=")]
    if r.returncode or not frames:
        raise RuntimeError(f"couldn't decode {path.name}: {r.stderr.strip()[-300:]}")
    return int(frames[-1])


def _cut(path: Path, info: af.MediaInfo, starts: list[float], mode: str, F: int, tmp: Path) -> list[Path]:
    """Write the pieces into tmp/ and check that together they hold every frame of the video once."""
    # Shift the input so its first video frame is at 0 (a video can start after its sound): the split points
    # and the forced keyframes are then both simply seconds from the first frame.
    v0 = float(info.extra.get("start_time") or 0.0)
    at = ",".join(f"{t - 0.4 / F:.6f}" for t in starts[1:])        # just before the piece's first frame
    if mode == "copy":
        ext = path.suffix if path.suffix.lower() in FORMATS else ".mov"
        codec = ["-c", "copy"]
    else:
        ext = ".mp4"
        if info.hdr:
            codec = ["-c:v", "hevc_videotoolbox", "-q:v", "75", "-profile:v", "main10", "-pix_fmt", "p010le",
                     "-tag:v", "hvc1", "-allow_sw", "1"]
        else:
            codec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p"]
        codec += ["-fps_mode", "passthrough"] + (["-force_key_frames", at] if at else [])
    cmd = [af.tool("ffmpeg"), "-v", "error", "-nostdin", "-copyts", "-itsoffset", f"{-v0:.6f}", "-i", str(path),
           "-map", "0:v:0",
           "-an", "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1", *codec,
           "-f", "segment", "-segment_format", FORMATS.get(ext.lower(), "mov"), "-reset_timestamps", "1"]
    if at:
        cmd += ["-segment_times", at]
    cmd += [str(tmp / f"piece%03d{ext}")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg couldn't cut {path.name}: {r.stderr.strip()[-400:]}")
    pieces = sorted(tmp.glob(f"piece*{ext}"))
    if len(pieces) != len(starts):
        raise RuntimeError(f"{path.name}: expected {len(starts)} pieces, ffmpeg made {len(pieces)}")
    want, got = _packets(path), sum(_decoded(p) for p in pieces)
    if got != want:
        raise RuntimeError(f"the pieces play {got} frames, the video has {want}")
    return pieces


def _index_file(root: Path) -> Path:
    return Path(root) / ".work" / "split" / "index.json"


def _index(root: Path) -> dict:
    try:
        return json.loads(_index_file(root).read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def already_split(root: Path, name: str, size: int) -> dict | None:
    """The record of an earlier cut of this video (same name and size), if there was one."""
    return _index(root).get(f"{Path(name).name}|{int(size)}")


def split(root: Path, cfg: dict, path: Path, force: bool = False, dry_run: bool = False, log=print) -> dict:
    """Cut one video into pieces beside it and move the original to .work/split/<stamp>/."""
    root, path = Path(root), Path(path)
    sig = _sig(path)
    p = plan(path, cfg, force=force)
    starts, dur = p["starts"], p["duration"]
    spans = [(a, b) for a, b in zip(starts, starts[1:] + [dur])]
    where = path.parent.name
    if len(starts) < 2:
        _checked[sig] = "one piece"
        log(f"{where}/{path.name}: {dur:.1f} s, stays whole")
        return {"source": f"{where}/{path.name}", "pieces": []}
    how = "stream copy" if p["mode"] == "copy" else "re-encoded (a hard cut between keyframes)"
    log(f"{where}/{path.name}: {dur:.1f} s -> {len(spans)} pieces of {min(b - a for a, b in spans):.1f}-"
        f"{max(b - a for a, b in spans):.1f} s, {how}" + (f", {p['cuts']} hard cuts" if p["cuts"] else ""))
    if dry_run:
        for i, (a, b) in enumerate(spans, 1):
            log(f"  p{i:02d}  {a:7.2f} - {b:7.2f} s")
        return {"source": f"{where}/{path.name}", "pieces": [], "spans": spans, "mode": p["mode"]}

    info = clips.info(path)
    key = photos.crop_key(path)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    kept = photos.unique(root / ".work" / "split" / stamp / cfg["paths"]["images"] / where, path.name)
    tmp = path.parent / f".splitting-{uuid.uuid4().hex[:8]}"
    tmp.mkdir()
    placed: list[Path] = []
    try:
        try:
            made = _cut(path, info, starts, p["mode"], p["fps"], tmp)
        except RuntimeError as e:
            if p["mode"] != "copy":
                raise
            log(f"  a stream copy didn't work ({e}); re-encoding instead")
            for f in tmp.iterdir():
                f.unlink()
            p["mode"] = "encode"
            made = _cut(path, info, starts, "encode", p["fps"], tmp)
        digits = max(2, len(str(len(made))))
        for i, f in enumerate(made, 1):
            dest = photos.unique(path.parent, f"{path.stem}_p{i:0{digits}d}{f.suffix}")
            os.rename(f, dest)
            placed.append(dest)
        kept.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(kept))               # out of the film, kept
    except BaseException:
        for f in placed:                                # our own new pieces: take them back out
            f.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)          # our own scratch folder
    _carry_over(root, cfg, key, placed)
    idx = _index(root)
    idx[key] = {"when": stamp, "from": f"{where}/{path.name}", "kept": str(kept.relative_to(root)),
                "mode": p["mode"], "pieces": [{"name": d.name, "start": round(a, 3), "end": round(b, 3)}
                                              for d, (a, b) in zip(placed, spans)]}
    f = _index_file(root)
    tmpf = f.with_name(f".{f.name}.{uuid.uuid4().hex[:6]}")
    tmpf.write_text(json.dumps(idx, indent=1))
    os.replace(tmpf, f)
    log(f"  -> {where}/{placed[0].name} ... {placed[-1].name}; the original is in {kept.relative_to(root)}")
    return {"source": f"{where}/{path.name}", "pieces": [f"{where}/{d.name}" for d in placed],
            "kept": str(kept.relative_to(root)), "mode": p["mode"]}


def _carry_over(root: Path, cfg: dict, key: str, pieces: list[Path]) -> None:
    """The original's hand crop and sets go to every piece."""
    from . import sets
    crops = photos.load_crops(root, cfg)
    if key in crops:
        for d in pieces:
            crops[photos.crop_key(d)] = dict(crops[key])
        photos._write_crops(root, cfg, crops)
    groups = sets.load(root, cfg)
    if groups["members"].get(key):
        for d in pieces:
            groups["members"][photos.crop_key(d)] = list(groups["members"][key])
        sets._save(root, cfg, groups)


def split_all(root: Path, cfg: dict, paths: list[Path] | None = None, force: bool = False, dry_run: bool = False,
              settle: float = 0.0, log=print, progress=None) -> dict:
    """Cut every long video in the inbox and the pools (or just `paths`)."""
    todo = list(paths) if paths is not None else candidates(root, cfg, settle=settle)
    out = {"split": [], "pieces": 0, "errors": []}
    for i, p in enumerate(todo, 1):
        try:
            r = split(root, cfg, p, force=force, dry_run=dry_run, log=log)
            if r["pieces"] or r.get("spans"):
                out["split"].append(r)
                out["pieces"] += len(r["pieces"]) or len(r.get("spans", []))
        except (RuntimeError, OSError, SystemExit) as e:
            try:
                _checked[_sig(p)] = str(e)
            except OSError:
                pass
            out["errors"].append(f"{p.parent.name}/{p.name}: {e}")
            log(f"{p.parent.name}/{p.name}: not cut: {e}")
        if progress:
            progress(i, len(todo))
    return out
