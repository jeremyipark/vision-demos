# sitting_broad_jump

Finds every **seated broad jump** in a side-on clip and measures it in
**meters**, with a weight plate in shot as the ruler. Two models through the
[VLM Run Gateway](https://www.vlm.run/gateway), so there are no weights to
download:

- [`sam3.1`](https://vlm.run/gateway/models/facebook-sam3.1) segments the plate.
- [`vitpose-plus-large`](https://vlm.run/gateway/models/usyd-community-vitpose-plus-large)
  poses every frame: the hips find the takeoff, the ankles give the distance.

How it works: [how-it-works.md](how-it-works.md).

The output is a 1080×1080 highlight reel of the jumps back to back: the clip on
top with a tape along the floor, and a number line below with a dot per jump.

![The third seated broad jump in mid-air, about halfway: a green tape running out along the floor from the start toward the athlete's feet, and the plate ruler tinted and outlined in blue; below, the first two jumps as dots on a number line, then the jump count, longest and average jump](readme_images/sitting_broad_jump_demo_thumbnail.jpg)

## Run it

1. **Get an API key** at [app.vlm.run/sign-in](https://app.vlm.run/sign-in).

2. **Set it** in a `.env` at the repo root:

   ```bash
   cp ../.env.example ../.env
   # paste your key after VLMRUN_API_KEY=
   ```

3. **Create the conda environment:**

   ```bash
   conda env create -f environment.yml
   conda activate sitting_broad_jump
   ```

4. **Add clips** to `data/input/`, one round each, filmed side-on from a level
   camera with a 45 cm plate on the floor in shot.

5. **Run it** from this directory:

   ```bash
   python main.py                                   # every clip in data/input/
   python main.py data/input/my_round.mov           # just this one
   python main.py --li "Your Name" --x @yourhandle  # with your credit in the corner
   ```

   Flags override their [`config.py`](config.py) value for that run only:

   | flag | what it sets |
   |---|---|
   | `CLIP` or `DIR` | clips, or folders of clips, to run (`INPUT`) |
   | `--plate 0.45` | the plate's diameter in meters |
   | `--uncut` | the whole clip, not just the jumps |
   | `--trim 10` | only the first 10 s of each clip, for a quick test |
   | `--fresh` | ignore the cache and call the models again |
   | `--li` `--x` `--ig` / `--no-credit` | the credit in the panel's corner |

## Output

One timestamped directory per clip under `data/output/`:

```
20261204-170000/
├── <clip>_broad_jump.mp4   # the jumps back to back, panel below
├── <clip>_jumps.csv        # one row per jump: distance, takeoff and landing times
├── jumps.json              # the same, plus every rejected candidate and why
├── summary.txt             # the round in plain text
└── run.json                # config, provenance, cost
```

Gateway replies are cached in `data/cache/`, and `data/` is gitignored.

## Accuracy and limits

The distances are estimates from one camera, not a tape measure, and they have
not been checked against a measured jump. The scale rests on a few assumptions
(all in [`config.py`](config.py)):

- **The plate is 45 cm** across (`--plate` if yours isn't) and sits on the floor
  at about the athlete's depth. The floor model corrects for the athlete being
  nearer or farther, but not for a plate far off to one side of the jump.
- **The camera is level**, with the horizon mid-frame. A degree or two of tilt
  moves distances by a few percent at most, but a clip filmed from a badly
  tilted phone will drift.
- **One athlete, side-on, in landscape**, with the whole jump in shot. Portrait
  clips don't leave room for the panel.
- **Distance is ankle to ankle**, from the feet at the start to the rear ankle at
  touchdown. ViTPose gives the ankle but not the heel or toes, so it will not
  match a score taken at the toe or the heel mark.

`jumps.json` lists every candidate that was rejected and why, so a missed or
extra jump is easy to trace.

## License

[Apache-2.0](../LICENSE).
