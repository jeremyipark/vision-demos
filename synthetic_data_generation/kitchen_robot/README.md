# Kitchen robot

<table>
  <tr>
    <td align="center"><img src="readme_images/auto_labeled.jpg" width="400" alt="The robot folding a towel, seen from its own eyes, with SAM 3.1 labels on the arms, towel and tableware"><br>Objects labeled with SAM 3.1</td>
    <td align="center"><a href="action_labeling/"><img src="action_labeling/readme_images/thumbnail.jpg" width="400" alt="The robot folding a towel with masks on the arms, towels and tableware, and an Action Timeline below"></a><br><a href="action_labeling/">Actions labeled with Qwen 4</a></td>
  </tr>
</table>

A home robot folds laundry in a Blender kitchen with simulated cloth, and [SAM 3.1](https://vlm.run/gateway/models/facebook-sam3.1)
labels the rendered video through the [VLM Run Gateway](https://www.vlm.run/gateway). The kitchen is inspired by the
[FineART](https://huggingface.co/datasets/lerobot/FineART) robot clips, and the whole scene was built with Claude Opus 5.6.

## Run

Needs macOS (Metal), Python 3.13, ffmpeg and `VLMRUN_API_KEY` for the labels.

```bash
pip install -r requirements.txt openai pillow

python simulate.py slow                              # fold the towel
python render.py --scene slow                        # -> data/laundry_robot.mp4
python segment.py --video data/laundry_robot.mp4     # -> data/laundry_robot_sam31.mp4
```

For the other scenes, use `basket` in place of `slow`, or leave it off; `render.py` prints the video path to label.
Settings are in `config.json`.

[action_labeling](action_labeling/) labels each action in the folding video, such as grasp, fold and lift, with Qwen 4.

<table>
  <tr>
    <td align="center"><img src="readme_images/folding_closeup.jpg" width="400" alt="White robot folding a blue towel"><br>Folding laundry</td>
    <td align="center"><img src="readme_images/waving.jpg" width="400" alt="White robot waving from behind the counter"><br>Waving</td>
  </tr>
</table>
