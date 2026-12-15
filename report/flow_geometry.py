"""Velocity fields of the two imposed flows in Figure 1."""

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch


def arrow(ax, start, end, *, axis=False):
    ax.add_patch(FancyArrowPatch(start, end, color="black", linewidth=.55 if axis else .95,
                                 arrowstyle="->" if axis else "-|>", mutation_scale=8,
                                 shrinkA=0, shrinkB=0))


def describe(ax, title, ux, uy):
    ax.text(.5, .89, title, transform=ax.transAxes, fontsize=9.5, ha="center", va="center")
    ax.text(148, 51, ux, va="center")
    ax.text(148, 32, uy, va="center")


def simple_shear(ax):
    describe(ax, "(a) Simple shear", r"$u_x=g(t)\,y$", r"$u_y=0$")
    arrow(ax, (10, 13), (10, 69), axis=True)
    arrow(ax, (10, 13), (128, 13), axis=True)
    ax.text(4, 69, "$y$", ha="center", va="center")
    ax.text(134, 13, "$x$", ha="center", va="center")
    # The fixed bottom layer is at y = 0. Arrow lengths grow linearly with y.
    for layer in range(1, 5):
        y = 13 + 14*layer
        for x in (23, 61, 99):
            arrow(ax, (x, y), (x + 7.25*layer, y))


def planar_extension(ax):
    describe(ax, "(b) Planar extension", r"$u_x=e\,x$", r"$u_y=-e\,y$")
    x, y = 66, 41
    for sign in (-1, 1):
        arrow(ax, (x + sign*6, y), (x + sign*57, y))
        arrow(ax, (x, y + sign*33), (x, y + sign*7))
    ax.plot(x, y, "ko", ms=2)
    ax.text(129, y, "$x$", ha="center", va="center")
    ax.text(x + 7, 73, "$y$", ha="center", va="center")


def draw_geometry(dst):
    with mpl.rc_context({"font.family": "DejaVu Serif", "font.size": 10,
                         "mathtext.fontset": "cm", "text.color": "black", "pdf.fonttype": 42}):
        fig = Figure(figsize=(6.1, 1.36), facecolor="white")
        width, height = 72 * fig.get_size_inches()
        for i, draw in enumerate((simple_shear, planar_extension)):
            ax = fig.add_axes([i*.516, 0, .484, 1])
            # Use points for both coordinates, with equal margins around the artwork.
            ax.set(xlim=(-11, .484*width - 11), ylim=(2, height + 2))
            ax.set_axis_off()
            draw(ax)
        fig.savefig(dst / "flow_geometry.pdf", metadata={"CreationDate": None})
