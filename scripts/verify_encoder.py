"""Verify frozen WavLM on a local human speech clip, without a classifier."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch
import transformers

from beyondwords.audio import decode_audio
from beyondwords.ml.features import WavLMExtractor, load_waveform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Speech clip with a source sample rate other than 16 kHz")
    args = parser.parse_args()
    payload = args.recording.read_bytes()
    runtime = decode_audio(payload)
    if runtime.original_sample_rate == runtime.sample_rate:
        parser.error("Use a source clip that exercises resampling.")
    training, training_rate = load_waveform(args.recording)
    assert runtime.sample_rate == training_rate == 16000
    assert len(training) == int(np.ceil(sf.info(args.recording).frames * 16000 / runtime.original_sample_rate))
    np.testing.assert_array_equal(training, runtime.samples)

    extractor = WavLMExtractor()
    started = perf_counter()
    extractor._load()
    load_ms = (perf_counter() - started) * 1000
    encoded = extractor.extract(training, training_rate)
    started = perf_counter()
    repeated = extractor.extract(runtime.samples, runtime.sample_rate)
    inference_ms = (perf_counter() - started) * 1000
    assert encoded.shape == (1536,) and np.isfinite(encoded).all()
    np.testing.assert_allclose(encoded, repeated, rtol=1e-5, atol=1e-6)

    # Independently pool the frame matrix for a clip within a single window.
    if len(training) <= 8 * training_rate:
        inputs = extractor._processor(training, sampling_rate=training_rate, return_tensors="pt")
        with torch.inference_mode():
            frames = extractor._model(**inputs).last_hidden_state[0].numpy().astype(np.float64)
        expected = np.concatenate([frames.mean(axis=0), frames.std(axis=0)])
        np.testing.assert_allclose(encoded, expected, rtol=1e-5, atol=1e-6)

    print(json.dumps({
        "recording_sha256": hashlib.sha256(payload).hexdigest(),
        "model": extractor.model_id,
        "revision": extractor.resolved_revision,
        "source_rate": runtime.original_sample_rate,
        "encoder_rate": runtime.sample_rate,
        "seconds": runtime.duration_seconds,
        "dimensions": encoded.size,
        "max_training_runtime_difference": float(np.max(np.abs(encoded - repeated))),
        "cpu_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "encoder_load_ms": round(load_ms, 1),
        "warm_embedding_ms": round(inference_ms, 1),
    }, indent=2))


if __name__ == "__main__":
    main()
