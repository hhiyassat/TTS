import re
from typing import Optional


class TextProcessor:
    @staticmethod
    def clean(text: str) -> str:
        text = text.strip()
        text = re.sub(r'[\.\?\!\,\;\:]+', '', text)
        return text.strip()
    
    @staticmethod
    def is_vocalized(text: str) -> bool:
        return any(ord(c) in range(0x064B, 0x065F) for c in text)
    
    @staticmethod
    def remove_last_diacritics(text: str) -> str:
        diacritics = '\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652'
        words = text.split()
        result = []
        for word in words:
            while word and word[-1] in diacritics:
                word = word[:-1]
            result.append(word)
        return ' '.join(result)

