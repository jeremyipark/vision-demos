# Street scene

A synthetic city street built with Claude Opus 5.6, Python and Blender, in four conditions: day, rainy dusk, night and snow. Each frame is
embedded with EmbeddingGemma 2 to see how far traffic moves it from the empty street.

## Run

macOS only. Embedding needs a [VLM Run](https://app.vlm.run) API key in `VLMRUN_API_KEY`.

```bash
conda env create -f environment.yml && conda activate synthetic-street

for s in day dusk night snow; do python render.py --scene $s; done   # about 80 minutes on an M5
python labels.py
python post.py
python embed.py
python analyze.py
python cluster_eval.py
python wide_charts.py
python animate_map.py
```

## Shout-out

Thanks to Daniel Zambrini ([post on X](https://x.com/DanielZambrini/status/2135395558596493812)): their
[squirrel-view-opus-5-6](https://github.com/Zambrini/squirrel-view-opus-5-6) repository was read as context for this project.
