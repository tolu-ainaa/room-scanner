"""Room Scanner: drop a video, get boxes, an inventory and a screenshot of each item.

Run with:  .venv\\Scripts\\python app.py   (or double-click "Start Room Scanner.bat")
"""

from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

# Keep uploads in our own folder, not the temp folder every Gradio app shares. Two apps (or two copies
# of this one) writing the same upload at once locks the file on Windows: "video not playable".
os.environ.setdefault("GRADIO_TEMP_DIR", str(Path(__file__).parent / ".gradio_tmp"))

import gradio as gr  # noqa: E402  (must come after GRADIO_TEMP_DIR is set)
import imageio_ffmpeg
import torch
from ultralytics import YOLOE

import teams as tm

ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODELS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = 0 if torch.cuda.is_available() else "cpu"
DEFAULT_CLASSES = "table, chair, carpet, rug, slippers, sink, floor, cabinet, bed, sofa, lamp, plant, towel, mirror, toilet"
SIZES = {"Small (fastest)": "s", "Medium": "m", "Large (most accurate)": "l"}

_models: dict[str, YOLOE] = {}


def load_model(size: str, prompt_free: bool) -> YOLOE:
    name = f"yoloe-26{size}-seg{'-pf' if prompt_free else ''}.pt"
    if name not in _models:
        _models[name] = YOLOE(str(MODELS_DIR / name))
    return _models[name]


@dataclass
class Track:
    label: str
    best_conf: float
    first_seen: float
    frames: int
    crop: object  # numpy image (BGR)


def crop_with_padding(img, box, pad=0.15):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0, int(x1 - bw * pad)); y1 = max(0, int(y1 - bh * pad))
    x2 = min(w, int(x2 + bw * pad)); y2 = min(h, int(y2 + bh * pad))
    crop = img[y1:y2, x1:x2].copy()
    # draw the actual box inside the padded crop so it's clear what was detected
    cv2.rectangle(crop, (int(box[0]) - x1, int(box[1]) - y1), (int(box[2]) - x1, int(box[3]) - y1), (0, 220, 255), 2)
    return crop


def new_run_dir() -> Path:
    run_dir = OUTPUT_DIR / time.strftime("%Y-%m-%d_%H-%M-%S")
    (run_dir / "items").mkdir(parents=True)
    return run_dir


def open_writer(path: Path, w: int, h: int, fps: float):
    writer = imageio_ffmpeg.write_frames(str(path), (w, h), fps=fps, codec="libx264",
                                         pix_fmt_in="bgr24", macro_block_size=1, quality=7)
    writer.send(None)
    return writer


def read_frames(video: str, stride: int):
    """Yield (index, time_s, frame) for every stride-th frame."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            yield i, i / fps, frame
        i += 1
    cap.release()


def scan_teams(video, teams_text, size_label, conf, stride, min_frames, pitch_filter, min_grass, other_spread,
               progress):
    team_list = tm.parse_teams(teams_text)
    if len(team_list) < 2:
        raise gr.Error("Type at least two teams, one per line, like:  Man United = red")
    model = load_model(SIZES[size_label], prompt_free=False)
    model.set_classes(["person"], model.get_text_pe(["person"]))

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    cap.release()
    stride = int(stride)

    # pass 1: track people, keep the ones on the pitch, collect shirt colours
    players: dict[int, tm.Player] = {}
    per_frame: list[list[tuple[int, list]]] = []
    off_pitch = set()
    for n, (i, t, frame) in enumerate(read_frames(video, stride)):
        progress(0.75 * i / total, desc=f"Finding players: frame {i}/{total}")
        r = model.track(frame, persist=n > 0, conf=conf, tracker="bytetrack.yaml", device=DEVICE, verbose=False)[0]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        dets = []
        b = r.boxes
        if b is not None and b.id is not None:
            for tid, c, xyxy in zip(b.id.int().tolist(), b.conf.tolist(), b.xyxy.tolist()):
                if pitch_filter and not tm.on_pitch(hsv, xyxy, min_grass):
                    off_pitch.add(tid)
                    continue
                p = players.setdefault(tid, tm.Player(first_seen=t))
                p.frames += 1
                colour = tm.shirt_colour(lab, hsv, xyxy)
                if colour is not None:
                    p.colours.append(colour)
                if c > p.best_conf:
                    p.best_conf, p.crop = c, crop_with_padding(frame, xyxy)
                dets.append((tid, xyxy))
        per_frame.append(dets)

    players = {k: p for k, p in players.items() if p.frames >= min_frames}
    progress(0.75, desc="Sorting players into teams by shirt colour")
    draw_colours = tm.assign_teams(players, team_list, other_spread)
    if not draw_colours:
        raise gr.Error("Not enough players found to sort into teams. Try lowering the confidence threshold.")

    # pass 2: draw team labels on the video and count players per team per frame
    run_dir = new_run_dir()
    out_video = run_dir / "annotated.mp4"
    writer = None
    visible = {name: [] for name in draw_colours}
    for n, (i, t, frame) in enumerate(read_frames(video, stride)):
        progress(0.75 + 0.25 * i / total, desc=f"Drawing teams: frame {i}/{total}")
        counts = dict.fromkeys(draw_colours, 0)
        for tid, xyxy in per_frame[n] if n < len(per_frame) else []:
            p = players.get(tid)
            if p is None:
                continue
            counts[p.team] += 1
            tm.draw_label(frame, xyxy, p.team, draw_colours[p.team])
        for name, c in counts.items():
            visible[name].append(c)
        if writer is None:
            writer = open_writer(out_video, frame.shape[1], frame.shape[0], fps / stride)
        writer.send(frame)
    if writer is not None:
        writer.close()

    gallery, rows = [], []
    for name in draw_colours:
        members = sorted((p for p in players.values() if p.team == name), key=lambda p: -p.best_conf)
        for k, p in enumerate(members, 1):
            path = run_dir / "items" / f"{name[:20].replace(' ', '_').replace('/', '-')}_{k:03d}.jpg"
            cv2.imwrite(str(path), p.crop)
            gallery.append((str(path), f"{name}  ·  {p.best_conf:.0%}  ·  {p.first_seen:.1f}s"))
        v = visible[name] or [0]
        rows.append([name, max(v), f"{sum(v) / len(v):.1f}", len(members)])

    headers = ["Team", "Most on screen at once", "Average on screen", "Tracked players (approx.)"]
    with open(run_dir / "inventory.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([headers, *rows])
    summary = (f"Sorted **{len(players)} tracked players** into teams"
               + (f", ignored **{len(off_pitch)} people off the pitch** (crowd, staff)" if pitch_filter else "")
               + f". Saved to `{run_dir}`.\n\n*\"Most on screen at once\" is the most reliable number. "
               "\"Tracked players\" over-counts because players get a new ID after camera cuts.*")
    return str(out_video), gr.update(value=rows, headers=headers), gallery, summary


def scan(video, mode, classes_text, size_label, conf, stride, min_frames,
         team_on, teams_text, pitch_filter, min_grass, other_spread, progress=gr.Progress()):
    if not video:
        raise gr.Error("Drop a video first.")
    if team_on:
        return scan_teams(video, teams_text, size_label, conf, stride, min_frames, pitch_filter, min_grass,
                          other_spread, progress)
    prompt_free = mode.startswith("Prompt-free")
    model = load_model(SIZES[size_label], prompt_free)
    if not prompt_free:
        names = [c.strip() for c in classes_text.split(",") if c.strip()]
        if not names:
            raise gr.Error("Type at least one object name, or switch to prompt-free mode.")
        model.set_classes(names, model.get_text_pe(names))

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    cap.release()
    stride = int(stride)

    run_dir = new_run_dir()
    out_video = run_dir / "annotated.mp4"
    writer = None

    tracks: dict[int, Track] = {}
    results = model.track(source=video, stream=True, conf=conf, vid_stride=stride, persist=True,
                          tracker="bytetrack.yaml", device=DEVICE, verbose=False)
    for i, r in enumerate(results):
        progress(min(1.0, i * stride / total), desc=f"Scanning frame {i * stride}/{total}")
        frame_time = i * stride / fps
        annotated = r.plot()
        if writer is None:
            h, w = annotated.shape[:2]
            writer = imageio_ffmpeg.write_frames(str(out_video), (w, h), fps=fps / stride, codec="libx264",
                                                 pix_fmt_in="bgr24", macro_block_size=1, quality=7)
            writer.send(None)
        writer.send(annotated)

        b = r.boxes
        if b is None or b.id is None:
            continue
        for tid, cls, c, xyxy in zip(b.id.int().tolist(), b.cls.int().tolist(), b.conf.tolist(), b.xyxy.tolist()):
            label = r.names[cls]
            t = tracks.get(tid)
            if t is None:
                tracks[tid] = Track(label, c, frame_time, 1, crop_with_padding(r.orig_img, xyxy))
            else:
                t.frames += 1
                if c > t.best_conf:
                    t.best_conf, t.crop = c, crop_with_padding(r.orig_img, xyxy)
    if writer is not None:
        writer.close()

    # keep tracks seen in enough frames (filters one-frame flickers)
    kept = sorted((t for t in tracks.values() if t.frames >= min_frames), key=lambda t: (t.label, -t.best_conf))

    gallery, inventory = [], {}
    for n, t in enumerate(kept, 1):
        path = run_dir / "items" / f"{n:03d}_{t.label.replace(' ', '_')}.jpg"
        cv2.imwrite(str(path), t.crop)
        gallery.append((str(path), f"{t.label}  ·  {t.best_conf:.0%}  ·  {t.first_seen:.1f}s"))
        inv = inventory.setdefault(t.label, {"count": 0, "best": 0.0, "first": t.first_seen})
        inv["count"] += 1
        inv["best"] = max(inv["best"], t.best_conf)
        inv["first"] = min(inv["first"], t.first_seen)

    rows = sorted(([k, v["count"], f"{v['best']:.0%}", f"{v['first']:.1f}s"] for k, v in inventory.items()),
                  key=lambda r: -r[1])
    headers = ["Item", "Count (approx.)", "Best confidence", "First seen"]
    with open(run_dir / "inventory.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([headers, *rows])

    summary = (f"Found **{len(inventory)} kinds of things**, {len(kept)} individual items. "
               f"Saved to `{run_dir}`.\n\n*Counts are approximate: if the camera looks away and back, "
               f"the same object can be counted twice.*")
    return str(out_video), gr.update(value=rows, headers=headers), gallery, summary


with gr.Blocks(title="Room Scanner") as demo:
    gr.Markdown("# Room Scanner\nDrop a video of a room (or a splat recording). Get boxes, an inventory and a picture of each item.")
    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.Video(label="Your video", sources=["upload"])
            mode = gr.Radio(["Find these objects (my list)", "Prompt-free (name everything it sees)"],
                            value="Find these objects (my list)", label="Mode")
            classes = gr.Textbox(DEFAULT_CLASSES, label="Objects to look for (comma-separated)", lines=3)
            with gr.Accordion("Settings", open=False):
                size = gr.Dropdown(list(SIZES), value="Large (most accurate)", label="Model size")
                conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold (lower = finds more, more mistakes)")
                stride = gr.Slider(1, 10, value=2, step=1, label="Scan every Nth frame (higher = faster)")
                min_frames = gr.Slider(1, 15, value=3, step=1, label="Ignore items seen in fewer than N scanned frames")
            with gr.Accordion("Team mode (sports)", open=False):
                team_on = gr.Checkbox(False, label="Turn on Team mode: find players and sort them into teams by shirt colour")
                teams_text = gr.Textbox("Man United = red\nRB Leipzig = blue", lines=3,
                                        label="Teams, one per line:  Name = colour",
                                        info="Colours: red, maroon, pink, orange, yellow, green, sky blue, blue, navy, "
                                             "white, grey, black, purple. Leave the colour off to name groups by size.")
                pitch_filter = gr.Checkbox(True, label="Ignore people off the pitch (crowd, staff)")
                min_grass = gr.Slider(0.05, 0.8, value=0.3, step=0.05,
                                      label="Pitch filter: how much grass must be around their feet")
                other_spread = gr.Slider(1.2, 5.0, value=2.5, step=0.1,
                                         label="'Other' strictness: lower = more players go to Other (keeper / ref)")
            go = gr.Button("Scan", variant="primary", size="lg")
        with gr.Column(scale=2):
            summary = gr.Markdown()
            video_out = gr.Video(label="Annotated video")
            table = gr.Dataframe(headers=["Item", "Count (approx.)", "Best confidence", "First seen"],
                                 label="Inventory", interactive=False)
    gallery = gr.Gallery(label="Each item found", columns=6, height="auto", object_fit="contain")

    mode.change(lambda m: gr.update(visible=not m.startswith("Prompt-free")), mode, classes)
    team_on.change(lambda on: [gr.update(interactive=not on)] * 2, team_on, [mode, classes])
    go.click(scan, [video_in, mode, classes, size, conf, stride, min_frames,
                    team_on, teams_text, pitch_filter, min_grass, other_spread],
             [video_out, table, gallery, summary])

if __name__ == "__main__":
    demo.queue().launch(inbrowser=True, server_name="127.0.0.1")
