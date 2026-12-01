---
title: BeyondWords
emoji: 🎙️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# BeyondWords

Upload a short English speech clip and paste its transcript to compare three estimates of listener-rated frustration intensity on a 1–10 scale.

The demo models were trained on 80 acted, human-rated clips from four HaessigDB speakers. In leave-one-actor-out evaluation, mean absolute error was 1.86 points for text, 1.73 for WavLM audio and 1.71 for audio plus text. Everyday-speech accuracy remains unverified. Walkthrough scores are illustrative.

The app processes uploads on its server and discards them after the request. Automatic transcription is disabled in this demo. Upload speech you have permission to share.

[HaessigDB](https://doi.org/10.5281/zenodo.18745894) · [Microsoft WavLM](https://huggingface.co/microsoft/wavlm-base-plus)
