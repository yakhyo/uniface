---
title: UniFace
colorFrom: red
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
license: mit
pinned: false
short_description: Face detection, landmarks, parsing, gaze and more
---

Demo of [UniFace](https://github.com/yakhyo/uniface), a face analysis library for Python.

Run it locally:

```bash
pip install gradio==6.34.0 -r requirements.txt
python app.py
```

Each model downloads the first time its task is used. The source is in the UniFace repository, under
`examples/huggingface/uniface`.
