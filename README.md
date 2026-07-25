# Prony Series Fit for DMA Master Curves

Turns DMA (dynamic mechanical analysis) master curve data — storage modulus and
tan delta vs. frequency — into a Prony series, the standard way to describe a
viscoelastic material (like a shape memory polymer) for finite element software
such as Abaqus.

This repo has two things in it: a **Python script** that does the fitting
automatically, and an **Excel workbook** that lets you do the same fitting by
hand, to build intuition for how it works.

## What's the actual problem?

A polymer's stiffness isn't one number — it depends on how fast you load it.
Load it fast and it acts stiff and glassy; load it slow and it acts soft and
rubbery. A Prony series is a way of describing that whole behavior as a sum of
20 simple "spring + dashpot" elements, each active at its own timescale. The
challenge is finding the strength of each of those 20 elements from real,
noisy experimental data — a step that's numerically unstable if you don't do
it carefully (see `weese_maxwell_fit.py` for the full explanation in the
docstring).

## Files

**`weese_maxwell_fit.py`** — reads a CSV of digitized master curve data
(frequency vs. storage modulus, frequency vs. tan delta) and automatically
fits a 20-term Prony series to it, using a regularized least-squares method
so the result comes out smooth and physically sensible instead of noisy and
unstable. Outputs a CSV of the fitted Prony parameters plus two plots (the
fitted curve overlaid on the data, and the diagnostic plot used to pick the
fitting parameters).

Run it with:
```
python weese_maxwell_fit.py plot-data.csv
```

**`weese_maxwell_fit_simple.py`** — the exact same fit, same results,
just written with plain loops and long variable names instead of compact
NumPy code, if you want to follow the logic step by step.

**`dma_synthetic_data.xlsx`** — a practice workbook with synthetic (made-up,
not real) DMA data at three temperatures. It's for learning: you manually
enter a "shift factor" for each temperature and watch the curves slide into
one continuous master curve, before ever touching the automated Python fit.
Instructions are on the first sheet.

**`plot-data.csv`** — the real data used by the Python script. It's digitized
from Figure 10 of the paper below (not original data collected by this
project).

## Data source

The master curve data in `plot-data.csv` was digitized from:

> Arrieta, S., et al. "Shape memory polymer simulation." *Mechanics of
> Materials*, vol. 68, 2014, pp. 95–103.
> https://doi.org/10.1016/j.mechmat.2013.08.008

All code in this repository is original.

## Requirements

Python 3, with `numpy`, `pandas`, `matplotlib`, and `scipy` installed.
