"""Draw charts, documents, patterns and plain shapes with exact labels for every region."""
import glob
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PALE = [(255, 255, 255)] * 5 + [(250, 248, 240), (240, 240, 240), (225, 235, 250), (30, 32, 40)]
INK = [(200, 30, 35), (240, 135, 30), (240, 205, 40), (45, 140, 60), (45, 100, 200), (125, 55, 160), (240, 140, 175), (120, 75, 40), (20, 20, 20), (130, 130, 130)]
FONTS = [f for f in glob.glob("/System/Library/Fonts/Supplemental/*.ttf")
         if any(k in f for k in ("Arial", "Georgia", "Times New Roman", "Verdana", "Courier New", "Trebuchet", "Tahoma"))]
VOCAB = ("the a of and in for total price report year data market sales open annual summary table figure results plan city water energy "
         "people health school music travel house garden winter summer north south first second method section value rate").split()


class Page:
    def __init__(self, rng, w, h, words):
        self.rng, self.w, self.h = rng, w, h
        self.dark = False
        bg = rng.choice(PALE)
        self.dark = sum(bg) < 200
        self.im = Image.new("RGB", (w, h), bg)
        self.d = ImageDraw.Draw(self.im)
        self.masks = {}
        self.mark("rectangle", (0, 0, w, h), words)

    def mark(self, shape, xy, words):
        for word in words:
            m = self.masks.setdefault(word, Image.new("1", (self.w, self.h)))
            getattr(ImageDraw.Draw(m), shape)(xy, fill=1)

    def shape(self, kind, xy, colour, words):
        getattr(self.d, kind)(xy, fill=colour)
        self.mark(kind, xy, words)

    def font(self, size):
        return ImageFont.truetype(self.rng.choice(FONTS), size)

    def text(self, xy, s, size, words=("text", "letters"), font=None, colour=None):
        font = font or self.font(size)
        colour = colour or ((235, 235, 235) if self.dark else self.rng.choice([(10, 10, 10)] * 4 + [(40, 60, 120), (90, 90, 90)]))
        self.d.text(xy, s, fill=colour, font=font)
        b = self.d.textbbox(xy, s, font=font)
        self.mark("rectangle", b, [*words, *(["number"] if any(c.isdigit() for c in s) else [])])
        return b


def document(rng, w, h):
    p = Page(rng, w, h, ["page", "paper", "document"])
    size = rng.randint(12, 26)
    font, y, left = p.font(size), 30, rng.randint(15, 60)
    p.text((left, y), " ".join(rng.choices(VOCAB, k=3)).title(), size * 2, ("text", "title", "letters"))
    y += size * 3
    while y < h - size * 2:
        if rng.random() < .12:
            y += size * 2
            continue
        s = " ".join(rng.choices(VOCAB, k=max(2, int((w - 2 * left) / size / 3.4)))) if rng.random() < .8 else f"{rng.choice(VOCAB)} {rng.randint(1, 9999)}"
        p.text((left, y), s, size, font=font)
        y += int(size * 1.5)
    return p


def chart(rng, w, h):
    p = Page(rng, w, h, ["chart", "graph"])
    l, t, r, b = 80, 60, w - 40, h - 70
    p.text((l, 15), " ".join(rng.choices(VOCAB, k=3)).title(), 24, ("text", "title", "letters"))
    grid = (90, 90, 90) if p.dark else (215, 215, 215)
    for i in range(6):
        y = b - i * (b - t) // 6
        p.d.line((l, y, r, y), fill=grid)
        p.text((25, y - 9), str(i * 20), 16, ("text",))
    kind, n = rng.choice(["bar", "bar", "line", "pie"]), rng.randint(3, 7)
    colours = rng.sample(INK, n)
    if kind == "bar":
        step = (r - l) / n
        for i in range(n):
            top = rng.randint(t, b - 30)
            p.shape("rectangle", (l + i * step + step * .15, top, l + i * step + step * .85, b), colours[i if n < 5 else 0], ["bar"])
            p.text((l + i * step + step * .2, b + 12), str(2015 + i), 18, ("text",))
    elif kind == "line":
        for c in colours[:rng.randint(1, 3)]:
            pts = [(l + i * (r - l) / 7, rng.randint(t, b)) for i in range(8)]
            p.d.line(pts, fill=c, width=5)
            for u, v in zip(pts, pts[1:]):
                ImageDraw.Draw(p.masks.setdefault("line", Image.new("1", (w, h)))).line((*u, *v), fill=1, width=24)
    else:
        a, box = 0, (l + 40, t, l + 40 + b - t, b)
        for i, c in enumerate(colours):
            e = 360 if i == n - 1 else a + rng.randint(20, 360 // n + 15)
            p.d.pieslice(box, a, e, fill=c)
            a = e
        p.mark("ellipse", box, ["circle"])
    return p


def pattern(rng, w, h):
    kind, step = rng.choice(["stripes", "dots", "checks", "grid", "blank"]), rng.randint(14, 60)
    p = Page(rng, w, h, {"stripes": ["stripes", "lines", "pattern"], "dots": ["dots", "circles", "pattern"], "checks": ["squares", "pattern", "tiles"],
                         "grid": ["grid", "lines", "pattern"], "blank": ["background"]}[kind])
    c = rng.choice(INK)
    if rng.random() < .7:
        p.d.rectangle((0, 0, w, h), fill=rng.choice(INK if kind == "blank" else [(255, 255, 255), rng.choice(INK)]))
    up = rng.random() < .5
    for i in range(0, max(w, h), step):
        if kind == "stripes":
            p.d.rectangle((i, 0, i + step // 2, h) if up else (0, i, w, i + step // 2), fill=c)
        elif kind == "grid":
            p.d.line((i, 0, i, h), fill=c, width=3), p.d.line((0, i, w, i), fill=c, width=3)
        elif kind != "blank":
            for j in range(0, max(w, h), step):
                if kind == "dots":
                    p.d.ellipse((i, j, i + step * .6, j + step * .6), fill=c)
                elif (i + j) // step % 2:
                    p.d.rectangle((i, j, i + step, j + step), fill=c)
    return p


def shapes(rng, w, h):
    p = Page(rng, w, h, ["background"])
    for _ in range(rng.randint(3, 9)):
        s = rng.randint(70, 260)
        x, y, c = rng.randint(0, w - 60), rng.randint(0, h - 60), rng.choice(INK)
        k = rng.choice(["circle", "square", "triangle", "word"])
        if k == "circle":
            p.shape("ellipse", (x, y, x + s, y + s), c, ["circle", "shape"])
        elif k == "square":
            p.shape("rectangle", (x, y, x + s, y + s), c, ["square", "shape"])
        elif k == "triangle":
            p.shape("polygon", [(x, y + s), (x + s, y + s), (x + s // 2, y)], c, ["triangle", "shape"])
        else:
            p.text((x, y), rng.choice(VOCAB).upper(), s // 2, colour=c)
    return p


def draw(seed):
    """(image, {word: mask}) for a seed. The same seed always gives the same picture."""
    rng = random.Random(seed)
    w, h = rng.choice([(400, 360), (640, 480), (480, 640), (800, 600)])
    p = rng.choice([document, document, chart, chart, pattern, shapes])(rng, w, h)
    masks = {k: np.asarray(m) for k, m in p.masks.items()}
    # Later drawing hides what is under it only for the plain background word.
    if "background" in masks and len(masks) > 1:
        masks["background"] = ~np.any([m for k, m in masks.items() if k != "background"], 0)
    return p.im, masks
