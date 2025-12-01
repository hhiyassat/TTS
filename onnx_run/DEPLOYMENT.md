# Deployment Guide for Other Languages (Kotlin, C++, JavaScript, etc.)

## What You Need

To deploy these ONNX models in Kotlin, C++, JavaScript, or any other language, you need:

### 1. ONNX Model Files (Required)

Copy these 3 files from `onnx_models/` directory:

```
fastpitch_encoder.onnx    (90 MB)
fastpitch_decoder.onnx    (84 MB)
hifigan_vocoder.onnx      (54 MB)
```

**Total: ~228 MB**

### 2. Vocabulary Mapping (Required)

You need the token-to-ID mapping. The vocabulary is 40 tokens (indices 0-39):

```json
{
  "0": "_pad_",
  "1": "_eos_",
  "2": "_sil_",
  "3": "_dbl_",
  "4": "_+_",
  "5": "<",
  "6": "b",
  "7": "t",
  "8": "^",
  "9": "j",
  "10": "H",
  "11": "x",
  "12": "d",
  "13": "*",
  "14": "r",
  "15": "z",
  "16": "s",
  "17": "$",
  "18": "S",
  "19": "D",
  "20": "T",
  "21": "Z",
  "22": "E",
  "23": "g",
  "24": "f",
  "25": "q",
  "26": "k",
  "27": "l",
  "28": "m",
  "29": "n",
  "30": "h",
  "31": "w",
  "32": "y",
  "33": "v",
  "34": "a",
  "35": "u",
  "36": "i",
  "37": "aa",
  "38": "uu",
  "39": "ii"
}
```

### 3. Text Preprocessing Implementation (Required)

You must implement Arabic text → token IDs conversion in your language. This involves:

1. **Arabic to Buckwalter transliteration**
   - Convert Arabic script to Buckwalter format
   - Handle diacritics (fatha, damma, kasra, shadda, etc.)
   - Reference: `text/phonetise_buckwalter.py` (lines 10-46)

2. **Buckwalter to Phonemes**
   - Convert Buckwalter text to phoneme sequence
   - Handle word boundaries, shadda, vowel normalization
   - Reference: `text/phonetise_buckwalter.py` (function `process_utterance`)

3. **Phonemes to Token IDs**
   - Map phoneme strings to vocabulary indices using the mapping above
   - Append `_eos_` token (ID: 1) at the end
   - Reference: `text/__init__.py` (function `tokens_to_ids`)

### 4. ONNX Runtime Library (Required)

Install the ONNX Runtime binding for your language:

- **Kotlin/Java**: `onnxruntime-android` or `onnxruntime-java`
- **C++**: `onnxruntime` C++ API
- **JavaScript**: `onnxruntime-node` or `onnxruntime-web`
- **Swift/iOS**: `onnxruntime-mobile-objc` or `onnxruntime-mobile-c`

## Minimal Deployment Package

For deployment, you need:

```
deployment/
├── models/
│   ├── fastpitch_encoder.onnx
│   ├── fastpitch_decoder.onnx
│   └── hifigan_vocoder.onnx
├── vocabulary.json          # Token-to-ID mapping (create from symbols.py)
└── README.md               # Your implementation guide
```

## What You DON'T Need

- ❌ Python code (except as reference)
- ❌ PyTorch or torch dependencies
- ❌ Training scripts or config files
- ❌ Any other Python files from this repository

## Implementation Checklist

- [ ] Copy 3 ONNX model files to your project
- [ ] Create vocabulary mapping (token → ID) in your language
- [ ] Implement Arabic → Buckwalter transliteration
- [ ] Implement Buckwalter → Phonemes conversion
- [ ] Implement Phonemes → Token IDs mapping
- [ ] Implement text cleaning (remove punctuation)
- [ ] Implement length regulation algorithm
- [ ] Set up ONNX Runtime for your language
- [ ] Implement encoder inference
- [ ] Implement decoder inference
- [ ] Implement vocoder inference
- [ ] Handle audio output (22050 Hz, mono, float32)

## Quick Start Example

See `README.md` section "Cross-Language Integration" for detailed implementation examples.

## Reference Files

If you need to understand the text processing logic, refer to:

- `text/symbols.py` - Complete vocabulary list
- `text/phonetise_buckwalter.py` - Arabic to Buckwalter and phoneme conversion
- `text/__init__.py` - Token to ID mapping functions
- `onnx_run/onnx_inference.py` - Complete Python pipeline reference

## Support

For questions about:
- **ONNX models**: See `README.md` Model Details section
- **Text processing**: See `README.md` Cross-Language Integration section
- **Implementation issues**: Compare with Python reference in `onnx_run/onnx_inference.py`

