"""Team mode: find players, drop people who aren't on the pitch, and sort players into teams by shirt colour.

No training. Steps:
1. Detect and track every "person" (YOLOE).
2. Keep only people standing on grass (removes fans, stewards, people in the stands).
3. Measure each player's shirt colour (upper-middle part of their box, grass pixels ignored).
4. Group players by colour (k-means), then match each group to the team whose colour you typed
   (e.g. "Man United = red"). Players who don't fit any group well (keepers, referee) become "Other".
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

# Named colours people are likely to type, as BGR
COLOURS = {
    "red": (40, 30, 200), "dark red": (30, 20, 130), "maroon": (40, 20, 110), "pink": (170, 100, 230),
    "magenta": (160, 40, 200), "purple": (130, 40, 110), "orange": (20, 120, 240), "yellow": (30, 220, 240),
    "gold": (40, 180, 210), "green": (50, 150, 40), "dark green": (30, 80, 20), "sky blue": (230, 180, 110),
    "light blue": (230, 190, 140), "blue": (180, 70, 30), "royal blue": (190, 70, 30), "navy": (90, 35, 20),
    "dark blue": (100, 40, 20), "white": (235, 235, 235), "grey": (140, 140, 140), "gray": (140, 140, 140),
    "black": (25, 25, 25), "claret": (60, 20, 120), "teal": (140, 140, 20),
}
OTHER = "Other (keeper / ref)"
OTHER_BGR = (200, 200, 200)


def to_lab(bgr) -> np.ndarray:
    px = np.uint8([[bgr]])
    return cv2.cvtColor(px, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


def parse_teams(text: str) -> list[tuple[str, tuple[int, int, int] | None]]:
    """'Man United = red' lines -> [(name, bgr or None)]."""
    teams = []
    for line in re.split(r"[\n;]", text):
        if not line.strip():
            continue
        name, _, colour = line.partition("=")
        colour = colour.strip().lower()
        teams.append((name.strip() or f"Team {len(teams) + 1}", COLOURS.get(colour)))
    return teams


def grass_mask(hsv: np.ndarray) -> np.ndarray:
    return cv2.inRange(hsv, (30, 40, 40), (90, 255, 255)) > 0


def on_pitch(hsv_frame: np.ndarray, box, min_grass: float = 0.3) -> bool:
    """True if the area around the person's feet is mostly grass."""
    h, w = hsv_frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if y2 >= h - 5:  # feet cut off by the bottom of the frame (close-up): assume on the pitch
        return True
    fx1, fx2 = int(max(0, x1 - 0.3 * bw)), int(min(w, x2 + 0.3 * bw))
    fy1, fy2 = int(max(0, y2 - 0.1 * bh)), int(min(h, y2 + 0.15 * bh))
    band = hsv_frame[fy1:fy2, fx1:fx2]
    if band.size == 0:
        return False
    return grass_mask(band).mean() > min_grass


def shirt_colour(lab_frame: np.ndarray, hsv_frame: np.ndarray, box):
    """Median Lab colour of the shirt area, ignoring grass. None if too little to go on."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    sx1, sx2 = int(x1 + 0.25 * bw), int(x2 - 0.25 * bw)
    sy1, sy2 = int(y1 + 0.15 * bh), int(y1 + 0.5 * bh)
    if sx2 - sx1 < 2 or sy2 - sy1 < 2:
        return None
    lab = lab_frame[sy1:sy2, sx1:sx2].reshape(-1, 3)
    hsv = hsv_frame[sy1:sy2, sx1:sx2].reshape(-1, 3)
    keep = ~grass_mask(hsv_frame[sy1:sy2, sx1:sx2]).reshape(-1)
    if keep.sum() < 6:
        return None
    # Prefer strongly coloured pixels: skips hair, skin shadows, white lettering and dark gaps.
    # If the kit itself is white/grey/black there won't be many, so fall back to everything.
    vivid = keep & (hsv[:, 1] > 70) & (hsv[:, 2] > 40)
    use = vivid if vivid.sum() >= max(6, 0.25 * keep.sum()) else keep
    return np.median(lab[use].astype(np.float32), axis=0)


WEIGHTS = np.array([0.5, 1.0, 1.0], np.float32)  # care less about brightness (shadows, floodlights)


def kmeans(x: np.ndarray, k: int, seed: int = 0, iters: int = 50):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(8):
        centres = [x[rng.integers(len(x))]]
        for _ in range(1, k):  # k-means++ start
            d = np.min([((x - c) ** 2).sum(1) for c in centres], axis=0)
            centres.append(x[rng.choice(len(x), p=d / d.sum()) if d.sum() > 0 else rng.integers(len(x))])
        c = np.array(centres)
        for _ in range(iters):
            lab = np.argmin(((x[:, None] - c[None]) ** 2).sum(2), 1)
            new = np.array([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        inertia = ((x - c[lab]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, c, lab)
    return best[1], best[2]


@dataclass
class Player:
    frames: int = 0
    colours: list = field(default_factory=list)
    best_conf: float = 0.0
    crop: object = None
    first_seen: float = 0.0
    team: str = OTHER


def assign_teams(players: dict[int, Player], teams, other_spread: float = 2.5) -> dict[str, tuple[int, int, int]]:
    """Cluster players by shirt colour and name each cluster. Returns team -> BGR for drawing."""
    ids = [i for i, p in players.items() if p.colours]
    k = len(teams)
    if len(ids) < k:
        return {}
    feats = np.array([np.median(players[i].colours, axis=0) for i in ids]) * WEIGHTS
    centres, labels = kmeans(feats, k)

    # match clusters to team names: by typed colour if given, otherwise biggest cluster first
    if all(c is not None for _, c in teams):
        refs = np.array([to_lab(c) for _, c in teams]) * WEIGHTS
        perm = min(itertools.permutations(range(k)),
                   key=lambda p: sum(((centres[j] - refs[p[j]]) ** 2).sum() for j in range(k)))
    else:
        order = np.argsort([-(labels == j).sum() for j in range(k)])
        perm = [0] * k
        for rank, j in enumerate(order):
            perm[j] = rank

    dist = np.sqrt(((feats - centres[labels]) ** 2).sum(1))
    draw = {}
    for j in range(k):
        name = teams[perm[j]][0]
        members = dist[labels == j]
        limit = max(18.0, other_spread * float(np.median(members))) if len(members) else 0
        # draw each team in its own average shirt colour
        mean_lab = (centres[j] / WEIGHTS).clip(0, 255).astype(np.uint8)
        draw[name] = tuple(int(v) for v in cv2.cvtColor(np.uint8([[mean_lab]]), cv2.COLOR_LAB2BGR)[0, 0])
        for idx in np.where(labels == j)[0]:
            players[ids[idx]].team = name if dist[idx] <= limit else OTHER
    draw[OTHER] = OTHER_BGR
    return draw


def draw_label(img, box, text, bgr):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), bgr, 2)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), bgr, -1)
    light = sum(bgr) > 380
    cv2.putText(img, text, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0) if light else (255, 255, 255), 1, cv2.LINE_AA)
