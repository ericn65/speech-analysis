import pandas as pd
from nltk.tokenize import word_tokenize

from speech_analysis.text.base_extractor import BaseTextFeatureExtractor
from speech_analysis.text.utils import get_stopwords, tokenize
from speech_analysis.utils.enums import LanguageEnum


class LexicalFeatureExtractor(BaseTextFeatureExtractor):
    """Extract lexical richness features from text."""

    name = "lexical"

    def __init__(self, language: LanguageEnum) -> None:
        super().__init__(language)
        self.stopwords = get_stopwords(language)

    def extract(self, text: str) -> pd.DataFrame:
        """Extract lexical richness features from the input text."""
        tokens = tokenize(text, self.language)
        raw_tokens = word_tokenize(text.lower())

        if not tokens:
            return pd.DataFrame(
                [
                    {
                        "unique_words": 0,
                        "type_token_ratio": 0.0,
                        "stopword_ratio": 0.0,
                    }
                ]
            )

        unique_words = len(set(tokens))
        total_words = len(tokens)

        features = {
            "unique_words": unique_words,
            "type_token_ratio": unique_words / total_words,
            "stopword_ratio": sum(1 for t in raw_tokens if t in self.stopwords)
            / max(len(raw_tokens), 1),
        }

        return pd.DataFrame([features])
