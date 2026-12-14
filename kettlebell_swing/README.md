# kettlebell_swing

Tracks **kettlebell swings** from a side-on clip: counts reps, measures each
rep's **peak bell velocity** (m/s) and **time per swing**, and averages every
rep into one **average swing**. Runs two models on the
[VLM Run Gateway](https://www.vlm.run/gateway), nothing to download:
[`sam3.1`](https://vlm.run/gateway/models/facebook-sam3.1) finds the bell, and
[`vitpose-plus-large`](https://vlm.run/gateway/models/usyd-community-vitpose-plus-large)
the body.

## Summary video (`average_form.py`)

Every rep from every set, averaged into one swing, with each set playing below
in sync. Plus a chart of time per swing across all reps.

<p align="center">
  <img src="readme_images/kettlebell_swing_demo_thumbnail.jpg" width="480" alt="The average kettlebell swing across 10 sets at the top of the swing, with a 2 by 5 grid of the ten sets below, all at the top too">
</p>

## One video per set (`main.py`)

The swing with pose and bell overlay, and a dot per rep at its peak velocity.

<p align="center">
  <img src="readme_images/kettlebell_swing_set10.jpg" width="480" alt="Set 10 at the top of its last rep, with a dot plot of peak velocity for reps 1 to 10 below">
</p>

## Run it

```bash
cp ../.env.example ../.env          # add your VLMRUN_API_KEY (app.vlm.run)
conda env create -f environment.yml
conda activate kettlebell_swing
```

Put clips in `data/input/`, one set per clip, filmed side-on with the whole
body and bell in frame. Name them `set01_…`, `set02_…` in order.

```bash
python main.py                         # one video per set
python average_form.py --name "You"    # summary video, after main.py
```

`average_form.py` reuses `main.py`'s cached results, so it costs nothing. It
needs several sets to be worth it; the grid shows up to 10.

Useful `main.py` flags: `--person-cm 178` (your height, which sets the m/s
scale), `--trim 10` (first 10 s only), `--fresh` (ignore the cache). Both
scripts take `--li`, `--x`, `--ig` for a credit line. Everything else is in
[`config.py`](config.py).

## Output

In `data/output/` (gitignored):

- **per set:** the video, `reps.json`, `plots.png`; with several sets, a
  `sets_velocity_<stamp>.png` comparing them
- **summary:** a 4:5 social video, a square video, `timing.png`,
  `timing_social.png` (16:9), and `average_form.json`

## How it works

1. ViTPose gives the skeleton; your height turns pixels into meters.
2. SAM finds the bell each frame. Behind the legs, where SAM loses it, the
   bell's position comes from the hands, and one smooth path is fit through all
   frames.
3. Reps are counted from the bell's height. Velocity is its speed along the
   arc; each rep's peak is the fastest point of the upswing.
4. A swing is backswing → top → backswing. For the average, every swing is
   time-aligned at the top, outliers are dropped, and the rest averaged.

## Limits

One camera, so speeds are estimates: they scale with the height you give, and
motion toward or away from the camera isn't seen (speeds can read low, not
high). Not checked against a velocity sensor. One person in frame, side-on.

## License

[Apache-2.0](../LICENSE).
