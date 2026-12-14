"""Offline reports for FITS characterization."""
from collections import defaultdict
from html import escape
import json
import numpy as np

def report(out, summary, frames, planes, cadence, plots=False):
    channels = defaultdict(list)
    for row in planes:
        channels[row["plane"]].append(row)
    table = []
    for name, rows in sorted(channels.items()):
        table.append((name, len(rows), float(np.median([r["median"] for r in rows])),
                      sum(r["clipped"] for r in rows)))
    charts = []
    if plots:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        def chart(filename, title, xlabel, ylabel, x, y, histogram=False):
            fig = Figure(figsize=(9, 4), layout="constrained")
            FigureCanvasAgg(fig)
            ax = fig.subplots()
            if histogram:
                ax.hist(y, bins="auto")
            else:
                ax.plot(x, y, ".-", markersize=2, linewidth=0.8)
            ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
            ax.grid(alpha=0.2)
            fig.savefig(out / filename, dpi=120)
            charts.append(filename)

        x = range(1, len(frames)+1)
        chart("background.png", "Global background proxy", "Frame index", "ADU",
              x, [r["background_adu"] for r in frames])
        chart("saturation.png", "Digitally clipped pixels", "Frame index", "Pixels",
              x, [r["clipped"] for r in frames])
        chart("temperature.png", "Sensor temperature", "Frame index", "Degrees C",
              x, [r["temperature"] if r["temperature"] is not None else np.nan for r in frames])
        if cadence:
            chart("cadence.png", "Midpoint interval distribution", "Seconds", "Intervals",
                  [], [r["interval_s"] for r in cadence], histogram=True)

    body = ["<!doctype html><html lang='en'><meta charset='utf-8'>",
            "<title>ExoWindow characterization</title>",
            "<style>body{font:16px system-ui;max-width:960px;margin:2rem auto;padding:0 1rem}"
            "td,th{padding:.5rem;border-bottom:1px solid #ccc;text-align:left}"
            "img{max-width:100%}pre{white-space:pre-wrap}</style>",
            "<h1>ExoWindow observation characterization</h1>",
            "<p>Global background estimates are sigma-clipped medians of a deterministic "
            "subsample; not local stellar sky measurements. Digital clipping is not a "
            "validated sensor linearity threshold. Timing remains provisional where flagged.</p>",
            "<h2>Sequence summary</h2><pre>" + escape(json.dumps(summary, indent=2)) + "</pre>",
            "<h2>Bayer channels</h2><table><tr><th>Plane</th><th>Frames</th>"
            "<th>Median ADU</th><th>Total clipped pixels</th></tr>"]
    for name, count, median, clipped in table:
        body.append(f"<tr><td>{escape(name)}</td><td>{count}</td><td>{median:.2f}</td><td>{clipped}</td></tr>")
    body.append("</table>")
    for filename in charts:
        body.append(f'<p><img src="{filename}" alt="{filename}"></p>')
    body.append("<h2>Data</h2><p>summary.json | frames.csv | bayer_statistics.csv | cadence.csv</p></html>")
    (out / "report.html").write_text("\n".join(body), encoding="utf-8")
