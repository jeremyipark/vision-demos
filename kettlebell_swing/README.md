# kettlebell_swing

Tracks **kettlebell swings** from a side-on clip: counts reps, measures each
rep's **peak bell velocity**, **time per swing** and **bell power**, and averages
every rep into one **average swing**. Two models on the
[VLM Run Gateway](https://www.vlm.run/gateway), nothing to download:
[`sam3.1`](https://vlm.run/gateway/models/facebook-sam3.1) finds the bell, and
[`vitpose-plus-large`](https://vlm.run/gateway/models/usyd-community-vitpose-plus-large)
the body.

How it works, and how bell power is calculated: [how-it-works.md](how-it-works.md).

## Summary video (`average_form.py`)

Every rep from every set, averaged into one swing, with each set playing below
in sync.

<p align="center">
  <img src="readme_images/kettlebell_swing_demo_thumbnail.jpg" width="480" alt="The average kettlebell swing across 10 sets at the top of the swing, with a 2 by 5 grid of the ten sets below, all at the top too">
</p>

## One video per set (`main.py`)

The swing with pose and bell overlay, and a dot per rep at its peak velocity.

<p align="center">
  <img src="readme_images/kettlebell_swing_set10.jpg" width="480" alt="Set 10 at the top of its last rep, with a dot plot of peak velocity for reps 1 to 10 below">
</p>

## Two sets side by side (`compare_sets.py`)

Two sets in sync, rep for rep, with each rep's **hip angle** at the bottom
(smaller = deeper hinge) and **peak bell power**. It ends on each set's most
powerful rep, so you can compare them directly. Green is the more powerful set, orange
the other, and a paler number means a weaker rep within its set.

<p align="center">
  <img src="readme_images/kettlebell_swing_compare_thumbnail.jpg" width="480" alt="Set 2, the most powerful set, beside set 9, the least powerful, both at the top of rep 5. Below each, every rep's hip angle and peak power: set 2 hinges deeper and makes more power">
</p>

## What goes with more power (`power_share.py`)

Every rep's hip angle at the bottom against its peak bell power, and the p-value
for six factors.

<p align="center">
  <img src="readme_images/kettlebell_swing_power.png" width="720" alt="What affects kettlebell swing power? On the left, a scatter plot of 55 reps from 10 sets with a 53 lb bell: power rises as the hip angle at the bottom gets smaller. On the right, p-values for six factors: hip speed, hip angle at bottom and knee speed are below 0.05; rep number, torso lean and hip angle at top are not. Below them, one rep at the bottom (47 degrees) and at the top (166 degrees)">
</p>

Across the 55 reps in this demo, more power went with a deeper hinge (r = -0.43,
p = 0.03) and, more strongly, with faster hips (r = 0.68, p < 0.01). Keep in mind:

- **It's a correlation** from one person on one day, not proof of cause.
- **The hinge link is mostly between sets.** Within a set it's weak and not
  significant (r = -0.22, p = 0.34). Hip speed holds both ways.
- **p-values** treat the set, not the rep, as the unit, and seven factors were
  tested with no correction. `python power_stats.py` shows both versions.

## Run it

```bash
cp ../.env.example ../.env          # add your VLMRUN_API_KEY (app.vlm.run)
conda env create -f environment.yml
conda activate kettlebell_swing
```

Set `PERSON_HEIGHT_CM` and `KETTLEBELL_WEIGHT_LB` in [`config.py`](config.py)
first. They're the ruler for m/s and watts. The defaults (179 cm, 53 lb) are the
demo's.

Put clips in `data/input/`, one set per clip, filmed side-on with the whole body
and bell in frame. Name them `set01_…`, `set02_…` in order. iPhone HDR clips need
`conda install -c conda-forge moltenvk` on a Mac, or the colors come out washed out.

```bash
python main.py                         # one video per set
python average_form.py --name "You"    # summary video, after main.py
python compare_sets.py 1 2 --outro 20  # any two sets, after main.py
python power_share.py                  # the power plot, after main.py (6+ sets)
```

`main.py` sends each new clip to the gateway, billed to your key. Results are
cached, so re-runs and the other scripts cost nothing. Useful flags: `--trim 10`
(first 10 s), `--fresh` (ignore the cache), `--person-cm 175`, and `--li` `--x`
`--ig` for a credit line. The rest is in [`config.py`](config.py).

Everything lands in `data/output/` (gitignored): per-set videos and plots, the
summary video, and one `social_<timestamp>/` folder per `compare_sets.py`,
`power_share.py` or `power_stats.py` run, so earlier versions stay put. The newest
`social_` folder has the comparison video, its thumbnail and the power plot, ready to post.

## Limits

One camera, so speeds and watts are estimates. They scale with the height you
give, and motion toward or away from the camera isn't seen, so they read low.
Power is what reaches the bell, not whole-body power. Not checked against a
velocity sensor. One person in frame, side-on.

## License

[Apache-2.0](../LICENSE).
