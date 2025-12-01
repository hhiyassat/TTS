# How to Create ONNX Models

This guide explains how to convert the PyTorch Arabic TTS models to ONNX format for deployment in other languages (Kotlin, C++, JavaScript, etc.).

## Prerequisites

Install required packages:

```bash
pip install torch torchaudio onnx onnxruntime pyyaml
```

## Step 1: Prepare Pretrained Models

Make sure you have the pretrained models in the `pretrained/` directory:

- `pretrained/fastpitch_ar_adv.pth` - FastPitch model weights
- `pretrained/hifigan-asc-v1/hifigan-asc.pth` - HiFi-GAN vocoder weights
- `pretrained/hifigan-asc-v1/config.json` - Vocoder configuration

## Step 2: Run ONNX Conversion

Navigate to the `onnx_run/` directory and run the conversion script:

```bash
cd onnx_run
python convert_to_onnx.py
```

This will create three ONNX models in `onnx_models/` directory:

- `fastpitch_encoder.onnx` (~90 MB, 23.39M parameters)
- `fastpitch_decoder.onnx` (~84 MB, 21.88M parameters)
- `hifigan_vocoder.onnx` (~54 MB, 13.93M parameters)

**Total size: ~228 MB**

## Step 3: Verify Conversion

Test the ONNX models:

```bash
cd onnx_models/test_python
python test_simple.py
```

This will generate a test audio file `test_output.wav` to verify the models work correctly.

## What Gets Created

The conversion script exports three separate ONNX models:

### 1. FastPitch Encoder (`fastpitch_encoder.onnx`)
- **Input**: Token IDs (int64, shape: [batch, seq_len])
- **Output**: Encoded features, duration predictions, pitch predictions
- **Purpose**: Converts Arabic text tokens to encoded features

### 2. FastPitch Decoder (`fastpitch_decoder.onnx`)
- **Input**: Length-regulated encoded features (float32, shape: [batch, mel_len, 384])
- **Output**: Mel spectrogram (float32, shape: [batch, 80, mel_len])
- **Purpose**: Converts encoded features to mel spectrogram

### 3. HiFi-GAN Vocoder (`hifigan_vocoder.onnx`)
- **Input**: Mel spectrogram (float32, shape: [batch, 80, time])
- **Output**: Audio waveform (float32, shape: [batch, 1, samples])
- **Purpose**: Converts mel spectrogram to audio waveform

## Configuration

The conversion uses these settings:

- **ONNX Opset Version**: 14
- **Dynamic Axes**: Batch and sequence length are dynamic
- **Model Format**: Separate encoder, decoder, and vocoder models

## Usage After Conversion

Once ONNX models are created, you can:

1. **Test with Python**:
   ```bash
   cd onnx_run
   python inference_onnx.py
   ```

2. **Deploy to Other Languages**:
   - Copy `onnx_models/` folder to your project
   - Use ONNX Runtime for your language (Kotlin, C++, JavaScript, etc.)
   - See `onnx_run/README.md` for detailed deployment guide

## Troubleshooting

### Error: Model file not found
- Make sure pretrained models are downloaded to `pretrained/` directory
- Check file paths in `config/inference.yaml`

### Error: CUDA out of memory
- Models are exported on CPU by default
- If using GPU, ensure sufficient memory

### Error: ONNX export failed
- Check PyTorch and ONNX versions are compatible
- Ensure all model dependencies are installed

## File Structure After Conversion

```
onnx_run/
├── convert_to_onnx.py          # Conversion script
├── onnx_converter.py           # Conversion utilities
├── onnx_inference.py           # ONNX inference engine
├── inference_onnx.py           # Test script
└── onnx_models/                # Generated ONNX models
    ├── fastpitch_encoder.onnx
    ├── fastpitch_decoder.onnx
    ├── hifigan_vocoder.onnx
    ├── vocabulary.json         # Token-to-ID mapping
    └── test_python/            # Test scripts
        ├── test_simple.py
        └── TEST_GUIDE.md
```

## Notes

- ONNX models are **not** included in the repository (too large, ~228 MB)
- You must generate them locally using this guide
- Models are exported with dynamic batch and sequence length support
- All models use ONNX opset version 14 for compatibility

## Next Steps

After creating ONNX models, see:
- `onnx_run/README.md` - Complete ONNX documentation
- `onnx_run/onnx_models/test_python/TEST_GUIDE.md` - Testing guide
- `onnx_run/README.md` section "Deployment Guide" - Cross-language integration

