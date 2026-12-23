# Backyard scene

A synthetic North Carolina backyard built with Claude Opus 5.6, Python and Blender. One fixed camera under the eave of a house: an empty
green yard, then a white-tailed doe walks in, grazes, looks up at the house and runs off. Each frame is embedded with EmbeddingGemma 2 to
see how far she moves it from the empty yard.

<table>
  <tr>
    <td align="center"><img src="readme_images/empty.jpg" width="400" alt="Empty yard"><br>Empty</td>
    <td align="center"><img src="readme_images/walking.jpg" width="400" alt="Doe walking in"><br>Walking in</td>
  </tr>
  <tr>
    <td align="center"><img src="readme_images/grazing.jpg" width="400" alt="Doe grazing"><br>Grazing</td>
    <td align="center"><img src="readme_images/running.jpg" width="400" alt="Doe running"><br>Running</td>
  </tr>
</table>

## Run

macOS only. Embedding needs a [VLM Run](https://app.vlm.run) API key in `VLMRUN_API_KEY`.

```bash
conda env create -f environment.yml && conda activate synthetic-backyard

python check_motion.py    # planted hooves must not slide
python render.py          # about 22 minutes on an M5, resumable
python post.py
python labels.py
python embed.py
python animate_map.py     # writes final/deer/
python live.py            # plays the clip into the socket at real speed
python animate_map.py --live
python cluster_eval.py    # charts and numbers; needs live.py
python publish.py deer
```

Timing, camera, sun and the doe's path are in `scene.json`. `show_s` is the part the two videos show; the embeddings and charts
use all 15 s. A quick look at any frame: `python render.py --stills 190`.

## Results

One 15 s clip, 360 frames. The doe never covers more than 4% of the picture.

| | |
|---|---|
| Median distance from the empty yard | no deer 0.002, deer 0.081 |
| Alarm (level set from the first second) | on at 1.5 s, just after her nose enters, off when she is gone at 13.0 s; one empty frame at 13.2 s barely crosses the level |
| k-means, 2 groups, no labels, live frames | 97% of frames in the matching group (raw pixels: 76%) |

| True label | Found: no deer | Found: deer |
|---|---|---|
| No deer | 28 | 0 |
| Deer | 4 | 108 |

`clusters.png` shows this matrix next to the two groups k-means found, with the line halfway between them. Both use only the 140 frames embedded live, the same ones that get a dot in the live video. On all 360 frames
the match is 97.5%. All 4 misses are frames where she is only partly in the picture, just as she enters or leaves. A frame counts as "deer" once she covers
0.1% of it; 5 frames with a smaller sliver of her count as "no deer". This is one synthetic clip, not compared with real footage.

### Live version

`backyard_embedding_map_live.mp4` replays a real run over the VLM Run WebSocket: the clip plays at normal speed, the newest frame is sent
as soon as the last one is answered, and a dot appears when its embedding arrived; dots from the second before the video starts are on the map from its first frame. 9.7 embeddings a second (the session cap is 10), about
98 ms round trip, none dropped. The map's axes are fixed beforehand from the offline embeddings, and the dot colors come from the 3D scene.

## How the doe is made

- **Body** (`yard/deer.py`): sculpted from blended shapes, skinned to a skeleton, covered in 130,000 hairs.
- **Motion** (`yard/gait.py`): every footfall is planned first, then the legs are solved to reach it. Four-beat walk, feet staggered to
  feed, a bounding run with the white tail up.
- **Reference**: proportions, coat and grazing posture come from watching three phone clips of real deer. The clips do not include a full
  walk or run, so those follow general deer gait patterns. No motion was tracked from video.

## Shout-out

Thanks to Daniel Zambrini ([post on X](https://x.com/DanielZambrini/status/2135395558596493812)): their
[squirrel-view-opus-5-6](https://github.com/Zambrini/squirrel-view-opus-5-6) repository was read as context for this project, mainly how
its trees branch and how its leaves glow with the sun behind them. The code here is written from scratch.
