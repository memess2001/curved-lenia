"""Animate a glider crossing the bump (h = sigma, offset 0.4 sigma, R = sigma / 4).

    python3 experiments/animate_step2.py

Writes results/step2/side_by_side.gif (seen from above, both kernels) and
results/step2/over_the_bump.gif (the same in perspective), and over_the_bump_plain.gif and
over_the_bump_normalised.gif (each alone, from the other side), and the same two with a grid on the
ground, the parameters, and a pause at the end (..._grid.gif). The dashed line is the geodesic; the black
dot is a point moving along it at the glider's speed on the plane.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from curved import CurvedLenia, geodesic_deflection, geodesic_path

OUT = ROOT / "results" / "step2"
H, B, R_OVER_S, R = 1.0, 0.4, 0.25, 36
SPEED = 0.0932 * R_OVER_S              # on the plane, in sigma per time unit, at dt = 0.1
EVERY, VIEW = 4, 3.0
INK, MUTED = "#191919", "#666666"
COLOR = {False: "#257de0", True: "#f47230"}
BODY = {False: ["#8fc0f7", "#257de0", "#0b3a75"], True: ["#fbc09a", "#f47230", "#7a2c05"]}
TITLE = {False: "Plain kernel", True: "Kernel normalised at each point"}
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK})


def film(sim, normalise):
    k = int(VIEW * sim.sigma)
    window = np.s_[sim.c - k:sim.c + k + 1, sim.c - k:sim.c + k + 1]
    frames = []
    result = sim.run(B, normalise, watch=lambda t, u: t % EVERY == 0 and frames.append(u[window].astype(np.float16)))
    return frames, result


def ramp(color):
    return LinearSegmentedColormap.from_list("ramp", ["#ffffff", color, INK])


def label(result, normalise):
    return (f"{TITLE[normalise]}\nturns {abs(result['deflection']):.0f}° "
            f"(dashed geodesic: {abs(float(geodesic_deflection(H, B))):.0f}°)")


def write_gif(shots, path, kernels=(False, True), hold=70):
    """Save with one shared palette (greys and the glider colours), dithered so that shading stays smooth.

    The last frame stays for `hold` milliseconds."""
    some = shots[::max(1, len(shots) // 6)]
    w, h = shots[0].size
    ramps = [["#000000", "#ffffff"]] + [["#ffffff", *BODY[m]] for m in kernels]
    bands = [LinearSegmentedColormap.from_list("ramp", c)(np.linspace(0, 1, w))[:, :3] for c in ramps]
    bands = Image.fromarray((255 * np.repeat(bands, h // 2, axis=0)).astype(np.uint8))
    sheet = Image.new("RGB", (w, h * len(some) + bands.size[1]))
    for k, shot in enumerate(some):
        sheet.paste(shot, (0, k * h))
    sheet.paste(bands, (0, h * len(some)))
    palette = sheet.quantize(255)
    shots = [shot.quantize(palette=palette, dither=1) for shot in shots]
    shots[0].save(path, save_all=True, append_images=shots[1:], duration=[70] * (len(shots) - 1) + [hold], loop=0, optimize=False)


def save_gif(fig, draw, count, path, dpi):
    fig.set_dpi(dpi)
    shots = []
    for i in range(count):
        draw(i)
        fig.canvas.draw()
        shots.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    write_gif(shots, path)


def side_by_side(films, path, point):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.5), layout="constrained")
    x = np.linspace(-VIEW, VIEW, 200)
    X, Y = np.meshgrid(x, x)
    artists = []
    for ax, normalise in zip(axes, (False, True)):
        frames, r = films[normalise]
        ax.contour(X, Y, np.exp(-X**2 - Y**2), levels=[0.1, 0.3, 0.5, 0.7, 0.9], colors="#c9c9c9", linewidths=0.8, zorder=2)
        im = ax.imshow(frames[0][::2, ::2].astype(float), origin="lower", extent=(-VIEW, VIEW) * 2, cmap=ramp(COLOR[normalise]), vmin=0, vmax=1.3, zorder=1)
        ax.plot(path[:, 0], path[:, 1], color=INK, lw=1.2, ls=(0, (4, 3)), zorder=3)
        trail, = ax.plot([], [], color=COLOR[normalise], lw=2, zorder=4)
        dot, = ax.plot([], [], "o", color=INK, ms=6, mec="white", mew=1, zorder=5)
        ax.set(xlim=(-VIEW, VIEW), ylim=(-VIEW, VIEW), xticks=[], yticks=[])
        ax.set_title(label(r, normalise), fontsize=11, loc="left")
        for side in ax.spines.values():
            side.set_color("#e6e6e6")
        artists.append((im, trail, dot, frames, r))

    def draw(i):
        for im, trail, dot, frames, r in artists:
            j = min(i, len(frames) - 1)
            im.set_data(frames[j][::2, ::2].astype(float))
            k = r["t"] <= j * EVERY
            trail.set_data(r["x"][k], r["y"][k])
            dot.set_data(*[[v] for v in point(i * EVERY)[:2]])
    n = max(len(a[3]) for a in artists)
    save_gif(fig, draw, n, OUT / "side_by_side.gif", 100)
    draw(int(0.62 * n))
    fig.savefig(OUT / "side_by_side.png", dpi=150)
    plt.close(fig)


def height(x, y):
    return H * np.exp(-x**2 - y**2)


def hidden(ax, x, y):
    """True where the bump stands between the camera and the surface point above (x, y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    M = ax.get_proj()
    back = np.linalg.inv(M)
    p = M @ np.array([x.ravel(), y.ravel(), height(x, y).ravel() + 0.004, np.ones(x.size)])
    p = p / p[3]
    ray = back @ (p + np.array([[0], [0], [1e-3], [0]]))    # another point on the same line of sight
    d = (ray / ray[3])[:3] - np.array([x.ravel(), y.ravel(), height(x, y).ravel() + 0.004])
    e, a = np.radians(ax.elev), np.radians(ax.azim)
    d *= np.sign(d.T @ [np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]) / np.linalg.norm(d, axis=0)
    out = np.zeros(x.size, bool)
    for s in np.linspace(0.02, 3, 150):
        out |= height(x.ravel() + s * d[0], y.ravel() + s * d[1]) > height(x, y).ravel() + 0.004 + s * d[2]
    return out.reshape(x.shape)


def over_the_bump(films, path, name, size, box, zoom, elev, azim, light, tone, relief=(), note="", hold=0):
    """One panel per film, in perspective. Whatever is behind the bump is drawn faintly.

    relief: curves (x, y) drawn on the ground. note: text at the bottom. hold: if given, stop at the last
    frame that shows the whole glider and keep it for this many milliseconds.
    """
    view = 2.3
    fine = np.linspace(-VIEW, VIEW, next(iter(films.values()))[0][0].shape[0])
    X, Y = np.meshgrid(*[np.linspace(-view, view, 160)] * 2)
    Z = height(X, Y)
    shade = (2 * X * Z * light[0] + 2 * Y * Z * light[1] + light[2]) / np.sqrt(1 + 4 * (X**2 + Y**2) * Z**2)
    shade = (shade - shade.min()) / np.ptp(shade)
    ground = np.clip(tone[0] + (tone[1] - tone[0]) * shade, 0, 1)[..., None] * np.array([1, 1, 0.99])
    flat = dict(rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False)
    fig = plt.figure(figsize=size, dpi=100)

    def line(ax, px, py, strength=1, **style):
        inside, back = (abs(px) < view) & (abs(py) < view), hidden(ax, px, py)
        out = []
        for part, alpha in ((~back, 0.85), (back, 0.25)):
            if (inside & part).any():
                x, y = (np.where(inside & part, q, np.nan) for q in (px, py))
                out += ax.plot(x, y, height(x, y) + 0.015, alpha=strength * alpha, **style)
        return out

    axes = {}
    for i, normalise in enumerate(films):
        w = 1 / len(films)
        ax = axes[normalise] = fig.add_axes([w * (i + box[0]), box[1], w * box[2], box[3]], projection="3d", computed_zorder=False)
        ax.plot_surface(X, Y, Z, facecolors=ground, zorder=1, **flat)
        ax.set(xlim=(-view, view), ylim=(-view, view), zlim=(0, 1))
        ax.set_box_aspect((2 * view, 2 * view, 1), zoom=zoom)
        ax.set_axis_off()
        ax.patch.set_visible(False)
        ax.view_init(elev=elev, azim=azim)
        fig.canvas.draw()                                  # fixes the projection that hidden() uses
        for curve in relief:
            line(ax, *curve, strength=0.2, color=INK, lw=0.8, zorder=1.5)
        line(ax, path[:, 0], path[:, 1], color=INK, lw=1.3, ls=(0, (4, 3)), zorder=2)
        fig.text(w * i + 0.02, 0.97, label(films[normalise][1], normalise), fontsize=11, va="top")
    fig.text(0.02, 0.03, note, fontsize=10, color=MUTED)
    fig.canvas.draw()
    empty = fig.canvas.copy_from_bbox(fig.bbox)            # the ground is drawn only once

    def shot(i):
        fig.canvas.restore_region(empty)
        renderer = fig.canvas.get_renderer()
        for normalise, ax in axes.items():
            frames, r = films[normalise]
            color = LinearSegmentedColormap.from_list("body", BODY[normalise])
            u, new = frames[min(i, len(frames) - 1)].astype(float), []
            seen = (u > 0.02) & (abs(fine[:, None]) < view) & (abs(fine) < view)
            if seen.any():                                 # the glider, as a finer patch just above the ground
                rows, cols = np.flatnonzero(seen.any(1)), np.flatnonzero(seen.any(0))
                rows, cols = np.arange(rows[0], rows[-1] + 1), np.arange(cols[0], cols[-1] + 1)
                if min(len(rows), len(cols)) > 2:
                    u = u[np.ix_(rows, cols)]
                    x, y = np.meshgrid(fine[cols], fine[rows])
                    alpha = np.clip(3 * u - 0.05, 0, 1) * np.where(hidden(ax, x, y), 0.25, 1)
                    face = np.dstack([color(np.clip(u, 0, 1))[..., :3], alpha])
                    new.append(ax.plot_surface(x, y, height(x, y) + 0.004, facecolors=face, **flat))
                    new[-1].do_3d_projection()
            t = r["t"] <= i * EVERY
            new += line(ax, r["x"][t], r["y"][t], color=COLOR[normalise], lw=2)
            for artist in new:
                artist.draw(renderer)
                artist.remove()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    def whole(i):
        """True if every glider is completely on the ground that is drawn and inside the picture."""
        for normalise, ax in axes.items():
            rows, cols = np.nonzero(films[normalise][0][min(i, len(films[normalise][0]) - 1)] > 0.1)
            if not len(rows):
                return False
            x, y = fine[cols], fine[rows]
            p = ax.get_proj() @ np.array([x, y, height(x, y), np.ones(len(x))])
            px, py = fig.transFigure.inverted().transform(ax.transData.transform((p[:2] / p[3]).T)).T
            if max(abs(x).max(), abs(y).max()) > view or min(px.min(), py.min(), 1 - px.max(), 1 - py.max()) < 0.02:
                return False
        return True

    count = max(len(frames) for frames, _ in films.values())
    if hold:
        count = 1 + max(i for i in range(count) if whole(i))
    shots = [shot(i) for i in range(count)]
    shots[-1 if hold else int(0.6 * count)].save(OUT / f"{name}.png")
    write_gif(shots, OUT / f"{name}.gif", tuple(films), hold or 70)
    plt.close(fig)


PAIR = dict(size=(10, 4.6), box=(0, -0.12, 1, 1.1), zoom=1.22, elev=52, azim=-66, light=(-0.75, 0.1, 1.0), tone=(0.62, 0.97))
SINGLE = dict(size=(7, 4.2), box=(-0.2, -0.62, 1.4, 2.3), zoom=1.0, elev=38, azim=68, light=(-0.26, 0.72, 0.64), tone=(0.58, 0.995))
NOTE = f"h / σ = {H:g}     b / σ = {B:g}     R / σ = {R_OVER_S:g}"


def ground_grid(view=2.28, lines=14):
    """Evenly spaced lines along x and y, to be drawn on the ground."""
    along = np.linspace(-view, view, 400)
    for v in view * (2 * np.arange(lines) + 1 - lines) / lines:
        yield along, np.full(400, v)
        yield np.full(400, v), along


if __name__ == "__main__":
    sim = CurvedLenia(H, R_OVER_S, R=R, store=False)
    with ThreadPoolExecutor(2) as pool:
        films = dict(zip((False, True), pool.map(lambda m: film(sim, m), (False, True))))
    s, track = geodesic_path(H, B)
    point = lambda t: [np.interp(SPEED * t, s, track[:, i]) for i in (0, 1)]
    side_by_side(films, track, point)
    over_the_bump(films, track, "over_the_bump", **PAIR)
    for normalise, name in ((False, "plain"), (True, "normalised")):
        over_the_bump({normalise: films[normalise]}, track, f"over_the_bump_{name}", **SINGLE)
        over_the_bump({normalise: films[normalise]}, track, f"over_the_bump_{name}_grid", **SINGLE,
                      relief=list(ground_grid()), note=NOTE, hold=1500)
