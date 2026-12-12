# Room Scanner

Drop in a video of a room (or a screen recording of a Gaussian splat) and get back:

- the video with **boxes, labels and outlines** drawn on every detected object
- an **inventory table**: each kind of item, roughly how many, best confidence and when it first appears
- a **gallery with a picture of each item**

It runs locally in your browser and uses [YOLOE](https://docs.ultralytics.com/models/yoloe/), an open-vocabulary YOLO model. You type the names of the objects you want (`table, chair, carpet, slippers, sink…`) and it finds them, with no training needed.

## Modes

- **Find these objects (my list):** detects only the names you type. This is the most reliable mode.
- **Prompt-free:** names everything it thinks it sees. Useful for brainstorming, but it makes mistakes.

## Team mode (sports)

Turn it on under **Settings → Team mode**. It finds every player, ignores people off the pitch
(crowd, staff), and sorts players into teams by shirt colour, with no training needed:

```
Man United = red
RB Leipzig = blue
```

Players are grouped by colour automatically, and each group is matched to the colour you typed.
Keepers and referees, whose kits don't match either team, go to **Other**. The inventory shows how
many players from each team are on screen. You can adjust how strict the pitch filter and the
"Other" group are in the same settings section.

## Setup (Windows)

You need Python 3.10+ and, ideally, an NVIDIA GPU. It also runs on the CPU, just more slowly.

```powershell
git clone https://github.com/tolu-ainaa/room-scanner.git
cd room-scanner
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

The requirements install the CUDA 12.8 build of PyTorch. On a machine without an NVIDIA GPU, remove the first line of `requirements.txt` before installing.

## Run

Double-click **`Start Room Scanner.bat`**, or run:

```powershell
.venv\Scripts\python app.py
```

Your browser opens at `http://127.0.0.1:7860`. The first scan in each mode downloads its model (about 90 MB each, plus a one-time 250 MB text encoder).

Each scan is saved to `outputs/<date_time>/` as `annotated.mp4`, `inventory.csv` and `items/*.jpg`.

## Tips

- Record slow, smooth camera moves. Splats blur and show floating artifacts during fast moves.
- If it misses things, lower the **confidence threshold** in Settings, for example to 0.15.
- Counts are approximate: if the camera looks away from an object and comes back, it can be counted twice.

## License

AGPL-3.0, the same license as [Ultralytics](https://github.com/ultralytics/ultralytics), which this app is built on. See [LICENSE](LICENSE).
