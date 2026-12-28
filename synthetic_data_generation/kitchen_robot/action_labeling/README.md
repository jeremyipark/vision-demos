# Action labeling

<p align="center">
  <img src="readme_images/thumbnail.jpg" width="600" alt="The robot folding a towel, seen from its own eyes, with colored masks on the arms, towels, tableware, plant and apples, the current action, and an Action Timeline below">
</p>

Auto-labels what the [kitchen robot](../) does in a synthetic video, rendered in Blender with a scene built by Claude Opus 5.6.
[SAM 3.1](https://vlm.run/gateway/models/facebook-sam3.1) masks the arms, towels, tableware, plant and apples, and
[Qwen 4](https://vlm.run/gateway/models/qwen-qwen4-35b-a3b) names each action from a short list of robot actions, and when it starts and ends, from every frame of the clip.
Both run through the [VLM Run Gateway](https://www.vlm.run/gateway), for about $0.10 in total. The layout is the one from
[robotics_action_labeling](https://github.com/jeremyipark/auto-labeling-demos/tree/main/robotics_action_labeling), which labels real robot clips.

## Run

Needs Python 3.13, ffmpeg and `VLMRUN_API_KEY` ([get a key](https://app.vlm.run/sign-in)), exported or in a `.env` at the repo root. First render
`laundry_robot.mp4` with the [kitchen robot](../) scripts, or pass `--video` to each script.

```bash
pip install -r requirements.txt

python segment.py     # masks with SAM 3.1    -> data/masks.npz
python label.py       # actions with Qwen 4   -> data/actions.json
python render.py      # draw the video        -> data/laundry_robot_action_labels.mp4
```

The prompt in `label.py` was tuned on this clip, and the labels are not perfect: some short steps, such as a quick grasp, are missed. Both models
can answer a little differently on a new run, so check the masks and labels before using them.
