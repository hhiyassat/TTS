# Arabic Text-to-Speech

High-quality Arabic text-to-speech synthesis using FastPitch model with HiFi-GAN vocoder.

## Features

- FastPitch adversarial model for Arabic TTS
- HiFi-GAN vocoder for high-fidelity audio
- Full support for Arabic diacritics and shadda
- Optimized settings for natural human-like voice
- Clean, modular architecture
- ONNX export support for deployment

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

Edit the text in `main.py`:

```python
TEXT_TO_SYNTHESIZE = "اللُّغَةُ العَرَبِيَّةُ لُغَةٌ جَمِيلَةٌ وَغَنِيَّةٌ بِالمَعَانِي"
```

Run:

```bash
python main.py
```

Output will be saved to `output/` directory.

## Creating ONNX Models

To create ONNX models for deployment in other languages (Kotlin, C++, JavaScript, etc.):

1. See `create_onnx.md` for detailed instructions
2. Run: `cd onnx_run && python convert_to_onnx.py`
3. This generates ONNX models in `onnx_models/` directory (~228 MB)

**Note**: ONNX model files are not included in the repository (too large). You must generate them locally using the guide.

## Project Structure

```
arabic_tts/
├── main.py                 # Main entry point
├── src/                    # Source code
│   ├── tts_engine.py      # TTS engine class
│   ├── config_loader.py   # Configuration loader
│   └── text_processor.py  # Text processing utilities
├── config/                 # Configuration files
│   └── inference.yaml     # Inference settings
├── onnx_run/              # ONNX conversion and inference
│   ├── convert_to_onnx.py # Convert PyTorch to ONNX
│   ├── inference_onnx.py  # ONNX inference script
│   ├── onnx_converter.py  # ONNX conversion utilities
│   ├── onnx_inference.py  # ONNX inference engine
│   └── onnx_models/        # Exported ONNX models
├── models/                 # Model definitions
├── text/                   # Text processing
├── utils/                  # Utilities
├── vocoder/                # Vocoder implementation
├── pretrained/             # Pretrained model weights
└── output/                 # Generated audio files
```

## Configuration

Edit `config/inference.yaml` to adjust:

- `default_speed`: Speaking speed (0.9 recommended)
- `default_denoise`: Denoiser strength (0.01 recommended)
- `default_speaker_id`: Speaker ID (0-3 available)

## Usage

### PyTorch Inference

```python
from src import TTSEngine, ConfigLoader

config = ConfigLoader('config/inference.yaml')
engine = TTSEngine(config)

result = engine.synthesize(
    text="أَنَا اِسْمِي مُحَمَّد",
    output_path="output/audio.wav",
    speed=0.9,
    denoise=0.01
)
```

### ONNX Inference

Convert models to ONNX:

```bash
cd onnx_run
python convert_to_onnx.py
```

Run ONNX inference:

```bash
cd onnx_run
python inference_onnx.py
```

Or programmatically:

```python
from onnx_run.onnx_inference import ONNXTTSEngine

engine = ONNXTTSEngine(
    encoder_path='onnx_run/onnx_models/fastpitch_encoder.onnx',
    decoder_path='onnx_run/onnx_models/fastpitch_decoder.onnx',
    vocoder_path='onnx_run/onnx_models/hifigan_vocoder.onnx'
)

result = engine.synthesize(
    text_input="أَنَا اِسْمِي مُحَمَّد",
    output_path="output/audio.wav",
    speed=0.9,
    speaker_id=0
)
```

## ONNX Models

The project supports ONNX model export for deployment. All ONNX-related files are in the `onnx_run/` directory.

See `onnx_run/README.md` for detailed documentation on:
- Model conversion
- Input/output specifications for each model
- Usage examples
- Configuration options

### Quick ONNX Usage

Convert models:
```bash
cd onnx_run
python convert_to_onnx.py
```

Run inference:
```bash
cd onnx_run
python inference_onnx.py
```

### Model Sizes

- `fastpitch_encoder.onnx` - 90MB
- `fastpitch_decoder.onnx` - 84MB
- `hifigan_vocoder.onnx` - 54MB
- Total: 228MB

## Model Support

- **Diacritics**: Fully supported (fatha, damma, kasra, etc.)
- **Shadda**: Fully supported (doubling mark)
- **Vocalized Text**: Recommended for best quality
- **Unvocalized Text**: Supported but lower quality

## Requirements

- Python 3.7+
- PyTorch 1.9+
- torchaudio 0.9+
- pyyaml
- librosa
- numpy
- onnxruntime (for ONNX inference)

## License

See individual LICENSE files in model directories.

## Credits

Based on [nipponjo/tts-arabic-pytorch](https://github.com/nipponjo/tts-arabic-pytorch)
