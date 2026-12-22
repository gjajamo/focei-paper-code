"""Plot the paired results from the 51-subject EBE iteration experiment."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median, quantiles

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


HERE = Path(__file__).resolve().parent
CAPS = tuple(range(4, 11))
METHODS = {"FULL_IMPLICIT_DIRECTIONAL_JVP", "ONE_STEP_NEWTON"}
# Exact matched cohort in the originally submitted figure, not all 22 archived starts.
STARTS = (0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21)


def read_pairs():
    fits = {}
    with (HERE / "fit_results.csv").open(newline="", encoding="utf-8") as f:
        for record in csv.DictReader(f):
            cap, start = int(record["ebe_cap"]), int(record["start_id"])
            if cap not in CAPS or start not in STARTS:
                continue
            method = record["method"]
            key = cap, start, method
            ofv, elapsed = (float(record[k]) for k in ("canonical_focei_value", "wall_sec"))
            if (method not in METHODS or key in fits or not math.isfinite(ofv)
                    or not math.isfinite(elapsed) or elapsed <= 0):
                raise ValueError(f"Invalid or duplicate endpoint: {key}")
            fits[key] = ofv, elapsed
    expected = {(cap, start, method) for cap in CAPS for start in STARTS for method in METHODS}
    if fits.keys() != expected:
        raise ValueError(f"Missing matched endpoints: {sorted(expected - fits.keys())}")
    pairs = {}
    for cap in CAPS:
        pairs[cap] = []
        for start in STARTS:
            ofv_i, sec_i = fits[cap, start, "FULL_IMPLICIT_DIRECTIONAL_JVP"]
            ofv_n, sec_n = fits[cap, start, "ONE_STEP_NEWTON"]
            pairs[cap].append((ofv_i - ofv_n, sec_i / sec_n))
    return pairs


def draw(pairs, dest):
    ink = "#24313c"
    blue = "#0077a8"
    orange = "#bf5900"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 4.1), sharey=True)
    fig.subplots_adjust(left=.105, right=.98, top=.76, bottom=.18, wspace=.27)
    equality = (0, 1)
    limits = ((-12, 200), (.26, 80))
    ticks = ((-10, -1, -.1, 0, .1, 1, 10, 100), (.5, 1, 2, 4, 8, 16, 32, 64))
    titles = ("A. OFV under the fitted EBE cap", "B. Elapsed optimization time")
    labels = ("OFV: Implicit minus 1-Step AD", "Time: Implicit ÷ 1-Step AD")
    for col, ax in enumerate(axes):
        ax.axhspan(3.58, 4.42, color="#f9eedf", zorder=0)
        ax.grid(axis="y", linewidth=.6, color="#e9edf1")
        if col == 0:
            ax.set_xscale("symlog", linthresh=.01)
        else:
            ax.set_xscale("log", base=2)
        ax.axvline(equality[col], color="#647382", linestyle=(0, (3, 2)), lw=.9, zorder=1)
        for cap, endpoints in pairs.items():
            values = [p[col] for p in endpoints]
            jitter = [(((i * 7) % 20) - 9.5) * .028 for i in range(20)]
            ax.scatter(values, [cap + j for j in jitter], s=9, color="#738695",
                       alpha=.48, linewidths=0, zorder=2)
            q1, _, q3 = quantiles(values, n=4, method="inclusive")
            ax.hlines(cap, q1, q3, color=ink, linewidth=2.2, zorder=3)
            ax.plot(median(values), cap, marker="D", markersize=4.8, color=ink,
                    markeredgecolor="white", markeredgewidth=.4, zorder=4)
        ax.set_xlim(*limits[col])
        shown = [p[col] for endpoints in pairs.values() for p in endpoints]
        if not all(limits[col][0] < value < limits[col][1] for value in shown):
            raise ValueError(f"Panel {col + 1} would clip a matched pair: {min(shown)}, {max(shown)}")
        ax.set_ylim(10.5, 3.5)
        ax.set_yticks(CAPS)
        ax.xaxis.set_major_locator(FixedLocator(ticks[col]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−")))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="both", length=0, pad=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(titles[col], loc="left", weight="bold", fontsize=10.6, pad=26)
        ax.set_xlabel(labels[col], labelpad=8)
        ax.text(0, 1.045, "Favors Implicit", transform=ax.transAxes, color=blue,
                fontsize=8.2, ha="left", va="bottom")
        ax.text(1, 1.045, "Favors 1-Step AD", transform=ax.transAxes, color=orange,
                fontsize=8.2, ha="right", va="bottom")
    axes[0].set_ylabel("Maximum EBE iterations", labelpad=9)
    fig.text(.105, .045, "Dots: matched starts. Diamonds: medians. Bars: interquartile ranges.",
             fontsize=8.5, color="#465867")
    fig.savefig(dest)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = read_pairs()
    print("cap,n_pairs,median_ofv_difference,median_time_ratio,one_step_lower,one_step_faster")
    for cap, points in pairs.items():
        ds, rs = zip(*points)
        print(f"{cap},{len(points)},{median(ds):.8g},{median(rs):.8g},"
              f"{sum(d > 0 for d in ds)},{sum(r > 1 for r in rs)}")
    draw(pairs, args.output)


if __name__ == "__main__":
    main()
