"""Figures of the paper. Each function draws from tables already saved by notebooks 06 to 08."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

PAGE = 7.16                                   # inches, full width of an IEEE page
NAMES = {"resnet101": "ResNet101", "densenet169": "DenseNet169", "best_single": "Best single network",
         "soft_voting": "Soft voting", "fixed_weight": "Best fixed weight", "confidence": "Confidence weighting",
         "logistic": "Logistic stacker", "mlp": "MLP stacker", "gate": "Gate"}
GATE, OTHER, LIGHT, INK = "#C2410C", "#44566C", "#9AA7B5", "#222222"
RES, DEN = "#1F5FA8", "#7A4FA3"


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "figure.dpi": 100, "savefig.bbox": "standard",
        "figure.constrained_layout.use": False})


def letter(fig, x, y, s):
    fig.text(x, y, s, fontsize=10, fontweight="bold", ha="left", va="top")


def _rows(ax, names, gate_bold=True):
    ax.set_yticks(range(len(names)), [NAMES[k] for k in names], fontsize=8)
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0)
    for t, k in zip(ax.get_yticklabels(), names):
        if k == "gate" and gate_bold:
            t.set_color(GATE)
            t.set_fontweight("bold")


# ------------------------------------------------------------------ Fig. 1: design

def design(counts: dict):
    """counts: images, units."""
    fig = plt.figure(figsize=(PAGE, 3.05))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, PAGE), ylim=(0, 3.05))
    ax.axis("off")
    letter(fig, 0.008, 0.985, "a")
    letter(fig, 0.515, 0.985, "b")
    T = lambda x, y, s, **k: ax.text(x, y, s, **{"fontsize": 7, "ha": "center", "va": "center", "color": INK, **k})
    dev, test, inner = "#DCE3EA", GATE, "#8FB0D3"
    # a: nested cross-validation
    T(0.28, 2.9, f"{counts['images']:,} images in {counts['units']} units (patients and copies)", ha="left", fontsize=8)
    x0, w, h = 0.72, 0.50, 0.17
    for o in range(5):
        y = 2.52 - 0.23 * o
        T(x0 - 0.08, y + h / 2, f"Round {o + 1}", ha="right")
        for f in range(5):
            ax.add_patch(Rectangle((x0 + f * (w + 0.03), y), w, h, fc=test if f == o else dev, ec="none"))
            if f == o:
                T(x0 + f * (w + 0.03) + w / 2, y + h / 2, "test", color="white")
    y1 = 2.52 - 0.23 * 4
    ax.plot([x0, x0], [y1 - 0.05, y1 - 0.12], color=LIGHT, lw=0.8)
    ax.plot([x0 + 4 * (w + 0.03) - 0.03] * 2, [y1 - 0.05, y1 - 0.12], color=LIGHT, lw=0.8)
    ax.plot([x0, x0 + 4 * (w + 0.03) - 0.03], [y1 - 0.12] * 2, color=LIGHT, lw=0.8)
    T(0.28, 1.30, "Inside each round, the other four fifths are split again:", ha="left")
    wi = 0.40
    for i in range(5):
        x = x0 + i * (w + 0.03) + 0.05
        for q in range(5):
            ax.add_patch(Rectangle((x, 0.62 + q * 0.105), wi, 0.09, fc=inner if q == 4 - i else dev, ec="none"))
        T(x + wi / 2, 0.52, f"pair {i + 1}")
    T(0.28, 0.32, "Blue: predicted by networks that never saw it; the fusion rules are fitted here.", ha="left")
    T(0.28, 0.16, "Orange: opened once, after all rules were frozen.", ha="left")
    # b: gate
    box = lambda x, y, w_, h_, s, fc="#F1F4F7", ec=LIGHT, **k: (
        ax.add_patch(FancyBboxPatch((x, y), w_, h_, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=0.8)), T(x + w_ / 2, y + h_ / 2, s, **k))
    arrow = lambda a, b, c=OTHER: ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=c, shrinkA=0, shrinkB=0))
    b0 = 3.84
    box(b0, 1.72, 0.55, 0.42, "MRI\nslice")
    box(b0 + 0.78, 2.24, 0.86, 0.36, "ResNet101", ec=RES)
    box(b0 + 0.78, 1.26, 0.86, 0.36, "DenseNet169", ec=DEN)
    arrow((b0 + 0.55, 1.99), (b0 + 0.78, 2.38))
    arrow((b0 + 0.55, 1.87), (b0 + 0.78, 1.48))
    box(b0 + 1.86, 1.68, 0.64, 0.50, "Gate\n8→16→2", fc="#FBEDE6", ec=GATE)
    arrow((b0 + 1.64, 2.32), (b0 + 1.98, 2.18))
    arrow((b0 + 1.64, 1.54), (b0 + 1.98, 1.68))
    T(b0 + 1.73, 2.80, "4 class probabilities from each network", ha="center")
    box(b0 + 2.68, 1.68, 0.56, 0.50, "Weighted\nmean")
    arrow((b0 + 2.50, 1.93), (b0 + 2.68, 1.93), GATE)
    ax.plot([b0 + 1.64, b0 + 2.96], [2.50, 2.50], color=RES, lw=0.8)
    arrow((b0 + 2.96, 2.50), (b0 + 2.96, 2.18), RES)
    ax.plot([b0 + 1.64, b0 + 2.96], [1.36, 1.36], color=DEN, lw=0.8)
    arrow((b0 + 2.96, 1.36), (b0 + 2.96, 1.68), DEN)
    T(b0 + 2.30, 2.60, "weight w", color=RES)
    T(b0 + 2.30, 1.26, "weight 1 − w", color=DEN)
    ax.plot([b0 + 2.96, b0 + 2.96], [0.98, 1.24], color=LIGHT, lw=0.0)
    T(b0 + 1.62, 0.86, "The other rules replace the gate: equal weights, one fixed weight,", ha="center")
    T(b0 + 1.62, 0.71, "confidence weights, a logistic stacker or an MLP stacker.", ha="center")
    T(b0 + 1.62, 0.48, "A test image is predicted by the round's five pairs;", ha="center")
    T(b0 + 1.62, 0.33, "their five fused outputs are averaged.", ha="center")
    return fig


# ------------------------------------------------------------------ Fig. 2: main result

def main_result(acc, comparisons, margin: float):
    """acc: index method; accuracy, low, high in percent. comparisons: rows with against, difference, low, high (points)."""
    fig = plt.figure(figsize=(PAGE, 2.75))
    a, b = fig.add_axes([0.185, 0.17, 0.295, 0.70]), fig.add_axes([0.685, 0.17, 0.295, 0.70])
    letter(fig, 0.008, 0.985, "a")
    letter(fig, 0.515, 0.985, "b")
    names = [k for k in ("resnet101", "densenet169", "best_single", "soft_voting", "fixed_weight", "confidence", "logistic", "mlp", "gate") if k in acc.index]
    for i, k in enumerate(names):
        r, c = acc.loc[k], GATE if k == "gate" else OTHER
        a.plot([r.low, r.high], [i, i], color=c, lw=1.4, solid_capstyle="butt")
        a.plot(r.accuracy, i, "D" if k == "gate" else "o", color=c, ms=5 if k == "gate" else 4.5)
    _rows(a, names)
    lo, hi = acc.low.min(), acc.high.max()
    a.set_xlim(np.floor(lo - 0.1), np.ceil(hi + 0.1))
    a.xaxis.grid(True, color="#E6EAEE", lw=0.6)
    a.set_axisbelow(True)
    a.set_xlabel("Test accuracy (%), 95% interval")
    e = comparisons
    b.axvspan(-margin, margin, color="#EBEEF1", zorder=0, lw=0)
    b.axvline(0, color=INK, lw=0.7, zorder=1)
    for i, (_, r) in enumerate(e.iterrows()):
        b.plot([r.low, r.high], [i, i], color=GATE, lw=1.4, solid_capstyle="butt")
        b.plot(r.difference, i, "D", color=GATE, ms=5)
    _rows(b, list(e.against))
    b.set_xlim(-1, 1)
    b.set_xticks([-1, -0.5, 0, 0.5, 1])
    b.set_xlabel("Error rate, gate minus other method (points)")
    b.text(0.0, 1.03, "← gate better", transform=b.transAxes, fontsize=7, ha="left", va="bottom")
    b.text(1.0, 1.03, "gate worse →", transform=b.transAxes, fontsize=7, ha="right", va="bottom")
    return fig


# ------------------------------------------------------------------ Fig. 3: why

def why(right_weight, averaging):
    """right_weight: weight the gate gave the right network, images with exactly one right.
    averaging: index method; one, one_low, one_high, five, five_low, five_high (error rate in percent)."""
    fig = plt.figure(figsize=(PAGE, 2.75))
    a, b = fig.add_axes([0.075, 0.17, 0.355, 0.70]), fig.add_axes([0.685, 0.17, 0.295, 0.70])
    letter(fig, 0.008, 0.985, "a")
    letter(fig, 0.515, 0.985, "b")
    v = np.asarray(right_weight)
    n, edges = np.histogram(v, bins=np.arange(0, 1.0001, 0.05))
    a.bar(edges[:-1], n, 0.05, align="edge", color=[GATE if x >= 0.5 - 1e-9 else LIGHT for x in edges[:-1]], ec="white", lw=0.6)
    a.axvline(0.5, color=INK, lw=0.7)
    a.set(xlim=(0, 1), xlabel="Weight the gate gave to the network that was right", ylabel="Images")
    top = n.max() * 1.28
    a.set_ylim(0, top)
    a.text(0.48, top * 0.97, f"wrong network\nfavored: {100 * (v <= 0.5).mean():.0f}%", ha="right", va="top", fontsize=7)
    a.text(0.52, top * 0.97, f"right network\nfavored: {100 * (v > 0.5).mean():.0f}%", ha="left", va="top", fontsize=7, color=GATE)
    names = [k for k in ("resnet101", "densenet169", "soft_voting", "fixed_weight", "confidence", "logistic", "mlp", "gate") if k in averaging.index]
    for i, k in enumerate(names):
        r = averaging.loc[k]
        for q, dy, c, mk in (("one", -0.17, LIGHT, "s"), ("five", 0.17, GATE if k == "gate" else OTHER, "o")):
            b.plot([r[f"{q}_low"], r[f"{q}_high"]], [i + dy] * 2, color=c, lw=1.3, solid_capstyle="butt")
            b.plot(r[q], i + dy, mk, ms=4.2, color=c if q == "five" else "white", mec=OTHER if q == "one" else c, mew=0.9)
    _rows(b, names)
    b.set_xlim(0, np.ceil(averaging[["one_high", "five_high"]].to_numpy().max() + 0.2))
    b.xaxis.grid(True, color="#E6EAEE", lw=0.6)
    b.set_axisbelow(True)
    b.set_xlabel("Test error rate (%), 95% interval")
    h = [plt.Line2D([], [], marker="s", ls="", mfc="white", mec=OTHER, ms=4.2, label="one trained model or pair"),
         plt.Line2D([], [], marker="o", ls="", color=OTHER, ms=4.2, label="average of five")]
    b.legend(handles=h, loc="lower center", bbox_to_anchor=(0.32, 1.0), ncols=2, handletextpad=0.2, columnspacing=1.0, borderpad=0)
    return fig


# ------------------------------------------------------------------ Fig. 4: calibration

def calibration(curves: dict, table):
    """curves: {method: {raw / scaled: (n, confidence, accuracy, ece)}}, average of five pairs.
    table: index method, columns one_raw, one_scaled, five_raw, five_scaled (ECE)."""
    fig = plt.figure(figsize=(PAGE, 2.75))
    axes = [fig.add_axes([0.065 + 0.255 * i, 0.17, 0.215, 0.215 * PAGE / 2.75]) for i in range(2)]
    c = fig.add_axes([0.745, 0.17, 0.235, 0.215 * PAGE / 2.75])
    for x, s in zip((0.008, 0.29, 0.575), "abc"):
        letter(fig, x, 0.985, s)
    for ax, (k, d) in zip(axes, curves.items()):
        ax.plot([0, 1], [0, 1], color=LIGHT, lw=0.8)
        for v, col, mk, ls, lab in (("raw", OTHER, "o", "-", "as fused"), ("scaled", GATE, "s", "--", "temperature-scaled")):
            n, conf, acc, e = d[v]
            big = n >= 20
            ax.plot(conf[big], acc[big], marker=mk, ms=3.6, lw=1.1, ls=ls, color=col, label=f"{lab}: {e:.3f}")
        ax.set(xlim=(0.25, 1.03), ylim=(0.25, 1.03), xlabel="Confidence", xticks=[0.4, 0.6, 0.8, 1.0], yticks=[0.4, 0.6, 0.8, 1.0])
        ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.02), title=f"{NAMES[k]}, calibration error", title_fontsize=8, alignment="left",
                  handlelength=1.8, borderpad=0, borderaxespad=0, labelspacing=0.3)
    axes[0].set_ylabel("Accuracy")
    names = list(table.index)
    for i, k in enumerate(names):
        r = table.loc[k]
        for q, dy in (("one", -0.17), ("five", 0.17)):
            c.annotate("", (r[f"{q}_scaled"], i + dy), (r[f"{q}_raw"], i + dy),
                       arrowprops=dict(arrowstyle="-|>", mutation_scale=6, lw=1.0, color=LIGHT if q == "one" else GATE, shrinkA=0, shrinkB=0))
            c.plot(r[f"{q}_raw"], i + dy, "s" if q == "one" else "o", ms=3.4, color=LIGHT if q == "one" else GATE)
    c.set_yticks(range(len(names)), [NAMES[k].replace(" ", "\n", 1) if len(NAMES[k]) > 11 else NAMES[k] for k in names], fontsize=7)
    c.set_ylim(len(names) - 0.4, -0.6)
    c.tick_params(axis="y", length=0)
    c.set_xlim(0, 0.06)
    c.set_xticks([0, 0.02, 0.04, 0.06])
    c.xaxis.grid(True, color="#E6EAEE", lw=0.6)
    c.set_axisbelow(True)
    c.set_xlabel("ECE, before → after scaling")
    h = [plt.Line2D([], [], marker="s", ls="", color=LIGHT, ms=3.6, label="one"), plt.Line2D([], [], marker="o", ls="", color=GATE, ms=3.6, label="average of five")]
    c.legend(handles=h, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncols=2, handletextpad=0.1, columnspacing=0.8, borderpad=0)
    return fig


# ------------------------------------------------------------------ Fig. 5: Grad-CAM

def gradcam(examples: list, hits):
    """examples: dicts with image, tumor, maps {member: heat}, truth, pred {member: class}.
    hits: columns group, kind, hit, low, high; hit rates in percent."""
    n = len(examples)
    fig = plt.figure(figsize=(PAGE, 3.35))
    size, gap, x0, top = 0.985, 0.03, 0.62, 3.05
    letter(fig, 0.008, 0.985, "a")
    letter(fig, 0.655, 0.985, "b")
    place = lambda x, y: fig.add_axes([x / PAGE, y / 3.35, size / PAGE, size / 3.35])
    size = (0.645 * PAGE - x0 - gap * (n - 1)) / n
    for j, e in enumerate(examples):
        for r, m in enumerate((None, "resnet101", "densenet169")):
            ax = place(x0 + j * (size + gap), top - 0.02 - (r + 1) * size - r * gap)
            ax.imshow(e["image"], cmap="gray", interpolation="bilinear")
            if m:
                ax.imshow(e["maps"][m], cmap="inferno", alpha=0.45, interpolation="bilinear")
                wrong = e["pred"][m] != e["truth"]
                ax.text(0.03, 0.03, ("wrong: " if wrong else "") + e["pred"][m], transform=ax.transAxes, fontsize=7, color="white",
                        fontweight="bold" if wrong else "normal", va="bottom", bbox=dict(fc="black", ec="none", alpha=0.65, pad=1.2))
            else:
                ax.set_title(e["truth"], fontsize=7, loc="center", pad=3)
            ax.contour(e["tumor"], [0.5], colors="#3DE0D0", linewidths=0.9)
            ax.axis("off")
            if j == 0:
                fig.text((x0 - 0.06) / PAGE, (top - 0.02 - (r + 0.5) * size - r * gap) / 3.35, ["MRI slice", "ResNet\n101", "DenseNet\n169"][r],
                         fontsize=7, ha="right", va="center")
    ax = fig.add_axes([0.757, 0.125, 0.23, 0.655])
    kinds = {"resnet101": ("ResNet101", RES, "o"), "densenet169": ("DenseNet169", DEN, "s"), "centre": ("always middle of head", OTHER, "D"),
             "random": ("randomized weights", LIGHT, "^")}
    groups = list(dict.fromkeys(hits.group))
    for i, g in enumerate(groups):
        for q, (k, (lab, c, mk)) in enumerate(kinds.items()):
            r = hits[(hits.group == g) & (hits.kind == k)].iloc[0]
            y = i + (q - 1.5) * 0.19
            ax.plot([r.low, r.high], [y, y], color=c, lw=1.2, solid_capstyle="butt")
            ax.plot(r.hit, y, mk, color=c, ms=4, label=lab if i == 0 else None)
    ax.set_yticks(range(len(groups)), [g.replace(" ", "\n", 1) for g in groups], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set(ylim=(len(groups) - 0.5, -0.5), xlim=(0, 100), xlabel="Peak of the map on the tumor (%)", xticks=[0, 25, 50, 75, 100])
    ax.xaxis.grid(True, color="#E6EAEE", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.1, 1.0), ncols=1, handletextpad=0.2, labelspacing=0.25, borderpad=0)
    return fig


# ------------------------------------------------------------------ follow-up: number of networks

def networks_curve(t):
    """t: columns kind, networks, error, low, high (percent). Errors against the number of averaged networks."""
    fig = plt.figure(figsize=(3.5, 2.7))
    ax = fig.add_axes([0.135, 0.155, 0.84, 0.70])
    look = {"ResNet101": (RES, "o", "-", -0.09), "DenseNet169": (DEN, "s", "--", 0.0), "mixed": (GATE, "D", "-", 0.09)}
    for k, (c, mk, ls, dx) in look.items():
        q = t[t.kind == k].sort_values("networks")
        ax.plot(q.networks + dx, q.error, ls, color=c, lw=1.2)
        ax.errorbar(q.networks + dx, q.error, [q.error - q.low, q.high - q.error], fmt=mk, ms=4.2, color=c, elinewidth=0.8,
                    label={"mixed": "both, mixed"}.get(k, f"{k} only"))
    ax.set(xlabel="Networks averaged", ylabel="Test error rate (%), 95% interval", xticks=sorted(t[t.kind.isin(look)].networks.unique()))
    ax.set_ylim(0, None)
    ax.yaxis.grid(True, color="#E6EAEE", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.46, 1.0), ncols=3, handletextpad=0.3, columnspacing=1.0, borderpad=0)
    return fig
