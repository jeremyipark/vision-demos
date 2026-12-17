# real_time

Runs realtime models on your webcam, live in your browser, through the
[VLM Run Gateway](https://www.vlm.run/gateway)'s realtime API. Pick models from the **Menu**: SAM 3.1,
ViTPose, HaMeR, PP-OCR, RF-DETR and Gemma 4.

![A webcam view with a cat drawn in red ink beside the person, SAM 3.1 at 30 fps and a LIVE badge in the corner](readme_images/real_time_demo_thumbnail.jpg)

## Run it

```bash
conda env create -f environment.yml
conda activate real_time
python server.py
```

Open the whole link it prints (`http://127.0.0.1:8767/?k=...`) in Chrome and press **Start**.
**F** goes fullscreen.

No API key needed: without one it runs free, one model at 10 fps. To go faster, add a key from
[app.vlm.run](https://app.vlm.run) with the key button under the video (tick the box to save it to
`.env`), or put it in `.env` yourself (`cp ../.env.example ../.env`).

## Drawing demo

For this demo I'm using SAM masks:

1. Open **Menu**, give SAM 3.1 a prompt (the default is `apple`), and tick **Draw**.
2. Hold the object up and **hold Space** to draw with it. **C** clears.

Settings → Aspect → *square 1:1* crops the view to a square for social posts.
Add `--li "Your Name" --x @you` to put your handles in the corner.
