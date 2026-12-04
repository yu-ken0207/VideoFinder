# VideoFinder

**English** | [繁體中文](README.zh-TW.md)

[![Tests](https://github.com/yu-ken0207/VideoFinder/actions/workflows/test.yml/badge.svg)](https://github.com/yu-ken0207/VideoFinder/actions/workflows/test.yml) [![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Upload a video and describe what you are looking for (for example "a person wearing a red shirt"). VideoFinder samples one frame per second, asks a local vision model through Ollama (gemma4:12b) whether the target appears, and streams the per-frame results to the web page. Built with FastAPI and OpenCV; the video never leaves your machine.

![VideoFinder demo: upload a video, type "a black SUV", and watch the per-second results until the match at second 5](docs/demo.gif)

The demo searches for `a black SUV`: seconds 0–4 come back as no match, second 5 is a match and the analysis stops. Waiting for the model is sped up; each frame took about 20 seconds on an RTX 5070 (12 GB). The web page is in Traditional Chinese.

Demo video: [Man Cycling on Town Streets](https://www.pexels.com/video/man-cycling-on-town-streets-12076839/) by [Marc Espejo](https://www.pexels.com/@badkz777/) on Pexels. The video is not included in this repository; download it from Pexels to try the same search.

## Features

- Upload a video and describe the target to find
- Web service built with FastAPI
- One frame per second extracted with OpenCV
- Each frame analyzed by Ollama `gemma4:12b`
- Per-frame results streamed back as they come in

## Tech stack

- Python 3.12
- FastAPI
- Uvicorn
- OpenCV
- Ollama Python client
- Jinja2

## Project structure

```text
VideoFinder/
├── app.py
├── main.py
├── requirements.txt
├── docs/
│   └── demo.gif
├── templates/
│   └── index.html
└── tests/
```

- `main.py`: the web app entry point
- `app.py`: an earlier command-line script that analyzes a single video directly
- `templates/index.html`: the web page
- `uploads/` and `frames/`: created on the first run to hold uploaded videos and extracted frames; not tracked by git

## Requirements

Before starting, make sure that:

1. Conda is installed
2. A conda environment named `VideoFinder` exists
3. The Python dependencies are installed
4. Ollama is running on this machine
5. The `gemma4:12b` model is downloaded

## Create the environment

```bash
conda create -y -n VideoFinder python=3.12 pip
conda activate VideoFinder
pip install -r requirements.txt
```

If your shell hasn't initialized conda yet:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate VideoFinder
```

## Download the Ollama model

Start Ollama and pull the vision model:

```bash
ollama pull gemma4:12b
```

To use a different vision model, change `VISION_MODEL` in `main.py` (and the model name in `app.py`). Older guides used `llama3.2-vision`; recent Ollama releases can no longer load it (`unknown model architecture: 'mllama'`).

## Run

```bash
cd VideoFinder
conda activate VideoFinder
uvicorn main:app --host 127.0.0.1 --port 8000
```

Then open in your browser:

```text
http://127.0.0.1:8000
```

If Ollama runs on another machine, point the app at it before starting:

```bash
export OLLAMA_HOST=http://<ollama-machine>:11434
```

## How to use

1. Open the home page
2. Upload a video file
3. Describe the target you want to find
4. Click `開始分析這支影片` (Start analyzing this video)
5. The page shows each extracted frame (one per second) with its result

For example:

- `a person wearing a red shirt`
- `a man riding a bicycle`
- `a white car`
- `a black SUV`

## API

### `GET /`

Returns the home page HTML.

### `POST /analyze`

Uploads a video and starts the analysis.

Form fields:

- `video`: the video file
- `object_str`: description of the target

Response:

- Per-frame results as streamed JSON

## How it works

1. Receive the uploaded video
2. Save it to `uploads/`
3. Extract one frame per second with OpenCV
4. Do basic image preprocessing on the frame
5. Ask the Ollama model about the frame
6. Stream the result back to the page

A frame counts as found only when the model answers YES with confidence 9 or higher (or gives no confidence score). The analysis stops at the first match, and the model is unloaded from memory afterwards.

## Notes

- Speed depends on the video length, your hardware, and the Ollama model
- Only one frame per second is analyzed
- The analysis fails if `gemma4:12b` isn't downloaded or Ollama isn't running
- `main.py` stores intermediate files in the local `uploads/` and `frames/` folders

## Troubleshooting

### 1. `conda activate VideoFinder` doesn't work

Run first:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate VideoFinder
```

### 2. Analysis fails after starting

Check:

- Is Ollama running?
- Is `gemma4:12b` downloaded?
- Can OpenCV read the video format?

### 3. Strange Python import errors

If your shell sets an extra `PYTHONPATH`, packages from elsewhere may get mixed in. If needed:

```bash
unset PYTHONPATH
```

Then activate the environment again.

## Tests

```bash
PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py'
```

The tests replace Ollama with fake answers, so no real model is needed. They check answer parsing, the match threshold, and the streamed per-frame results. GitHub Actions runs them on every push.

## Development notes

- The main entry point is `main.py`
- For the script version of the flow, see `app.py`:

```bash
python app.py man-cycling-on-town-streets.mp4 "a black SUV"
```

## License

Apache-2.0, see [LICENSE](LICENSE).
