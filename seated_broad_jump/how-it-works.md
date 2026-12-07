# How it works

Code: [`src/plate.py`](src/plate.py) finds the ruler and models the floor,
[`src/jumps.py`](src/jumps.py) finds and measures the jumps. Every threshold
is in [`config.py`](config.py).

## The ruler

The plate never moves, so SAM 3.1 segments it on three stills (first, middle,
last) instead of tracking it. The first is the ruler; the others confirm it
stayed put.

- **Prompt:** `"black weight plate"`. `"barbell weight plate"` missed it on 8 of 9 stills.
- **Size:** the height of the mask's largest blob. Vertical, because a camera a
  little off square-on narrows the disc but never shortens it.
- **Assumption:** 450 mm across, the IWF standard (`--plate` to change it).

## The floor

The plate gives the scale only at its own depth, and the athlete may sit nearer
or farther. In one sample round the bench is nearer the camera than the plate,
and a flat ratio reads every jump about 20% long.

So the floor is modelled as a **level camera** sees it: a floor point `d` px
below the horizon is `camera height / d` meters per px. The plate's floor
contact and size give the camera height, and each foot is measured at its own
row.

**Assumption:** the camera is level, so the horizon is the middle row
(`CAMERA_HORIZON`). A degree or two of pitch shifts distances a few percent.

## Finding a jump

- **Takeoff:** the hips move forward faster than 1.5 m/s.
- **Seated start:** before that, the feet sat still for 0.4 s, with the hips at
  most 0.65 m above the ankles (a bench is about 0.45 m, standing about 0.9 m).
  Walking back to the bench starts standing, so it never counts.
- **Touchdown:** the lower ankle leaves the floor by 6 cm, then the first 3
  frames with the feet nearly stopped. Not a held landing: athletes often walk
  straight off.

## The distance

**Ankle to ankle**, horizontal on the floor: from the feet at the start (the mean
ankle) to the **rear ankle** at touchdown. ViTPose gives the ankle but not the
heel or toes, so the ankle is the one point on the foot it can place. It's the
same point at both ends, so the distance equals heel to heel; it's not the
toe-line score of a standing broad jump. `DISTANCE_POINT = "mean_ankle"`
measures to the midpoint of the feet instead.
