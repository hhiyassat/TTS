#!/usr/bin/env python3

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src import TTSEngine, ConfigLoader
from src.text_processor import TextProcessor


TEXT_TO_SYNTHESIZE = "اللُّغَةُ العَرَبِيَّةُ لُغَةٌ جَمِيلَةٌ وَغَنِيَّةٌ بِالمَعَانِي"
OUTPUT_FILE = "output/output_arabic.wav"

SPEED = 0.9
DENOISE = 0.01
SPEAKER_ID = 0
PITCH_MUL = 0.98
PITCH_ADD = 0.0
VOWELIZER = None


def main():
    config = ConfigLoader('config/inference.yaml')
    engine = TTSEngine(config)
    
    print(f"Using device: {engine.device}")
    print(f"Loading model from: {config.get_model_path()}")
    engine.load_model(vowelizer=VOWELIZER)
    print("Model loaded successfully!")
    
    processed_text = TextProcessor.remove_last_diacritics(TEXT_TO_SYNTHESIZE)
    print(f"Original text: {TEXT_TO_SYNTHESIZE}")
    print(f"Processed text (last diacritics removed): {processed_text}")
    
    result = engine.synthesize(
        text=processed_text,
        output_path=OUTPUT_FILE,
        speed=SPEED,
        denoise=DENOISE,
        speaker_id=SPEAKER_ID,
        pitch_mul=PITCH_MUL,
        pitch_add=PITCH_ADD,
        vowelizer=VOWELIZER
    )
    
    print(f"\n✓ Saved audio to: {result['output_path']}")
    print(f"  Text: {result['text']}")
    print(f"  Duration: {result['duration']:.2f} seconds")
    print(f"  Sample rate: {result['sample_rate']} Hz")


if __name__ == '__main__':
    main()

