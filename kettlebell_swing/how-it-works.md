# How it works

1. ViTPose gives the skeleton; your height turns pixels into meters.
2. SAM finds the bell each frame. Behind the legs, where SAM loses it, the
   bell's position comes from the hands, and one smooth path is fit through all
   frames.
3. Reps are counted from the bell's height. Velocity is its speed along the
   arc; each rep's peak is the fastest point of the upswing.
4. A swing is backswing → top → backswing. For the average, every swing is
   time-aligned at the top, outliers are dropped, and the rest averaged.
5. Hip and knee angles come from the leg nearest the camera.

## How bell power is calculated

We measure how fast mechanical energy is delivered to the kettlebell on each
upswing, using a single side-on camera at 30 fps.

**Step 1: energy on every frame (in joules)**

Bell Energy = `12.02` × (bell speed in m/s)² + `235.83` × (bell height above bottom in meters)

- `12.02` is half of the 53 lb (`24.04 kg`) kettlebell (`0.5 × m`). This is
  kinetic energy: how fast it's moving.
- `235.83` is the bell's weight in newtons (`24.04 kg × 9.81 m/s²`). This is
  potential energy: how high it's lifted.
- Both speed and height come from the 2D side-on video, converted from pixels to
  meters using your standing height (e.g., `1.79 m` / `179 cm`).

Using a different bell? Set `KETTLEBELL_WEIGHT_LB` in `config.py` and both
numbers update.

**Step 2: power on every frame (in watts)**

Bell Power = (change in smoothed Bell Energy per frame) ÷ `0.0333 seconds`

- `0.0333 seconds` is the time between frames at 30 fps. The change per frame is
  averaged over the frames just before and after.
- Energy is lightly smoothed first (5 frames), and power after (3 frames), so
  tracking jitter doesn't create fake spikes. This also trims real peaks a little.
- Peak Power is the single highest wattage on the upswing of each rep.

**Assumptions baked in**

- **2D only:** all motion is assumed to happen flat across the camera plane.
  Motion toward or away from the camera isn't visible.
- **Height ruler:** you enter your height. The pose model sees eyes and ankles, not
  the top of your head or your soles, so your eye-to-ankle distance when upright is
  taken as 90% of your height, a typical adult proportion
  (`EYE_TO_ANKLE_FRACTION` in `config.py`). Yours may differ a little. Leaning
  back at the top shortens it by only 1-2%.
- **Checked against the bell:** with this ruler the 24 kg bell measures about 18 cm
  across in all 10 demo sets, the size a solid iron ball of that weight should be.
- **Bell only:** this is energy going into the 24.04 kg bell, not the energy moving
  your own torso or arms. Treat absolute watts as estimates and focus on relative
  comparisons (set to set, or rep to rep).
