# Python Test Scripts

This folder contains simple Python test scripts to verify the ONNX models work correctly.

## Files

- `test_simple.py` - Simple test script that runs the complete TTS pipeline
- `TEST_GUIDE.md` - Complete guide on how to use the test script
- `test_output.wav` - Generated audio output (created when you run the script)

## Quick Start

```bash
cd onnx_run/onnx_models/test_python
python3 test_simple.py
```

## Requirements

```bash
pip install onnxruntime numpy torch torchaudio
```

## How It Works

The script uses relative paths to access the ONNX models and vocabulary:

- `../fastpitch_encoder.onnx`
- `../fastpitch_decoder.onnx`
- `../hifigan_vocoder.onnx`
- `../vocabulary.json`

All models and vocabulary are in the parent `onnx_models/` directory.

See `TEST_GUIDE.md` for detailed documentation.
