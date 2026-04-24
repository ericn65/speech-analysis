import string

import pandas as pd

from speech_analysis.text.base_extractor import BaseTextFeatureExtractor
from speech_analysis.text.utils import tokenize


class BasicTextFeatureExtractor(BaseTextFeatureExtractor):
    """
    Extracts basic text features such as word count, character count,
    punctuation count, and average word length.

    Methods
    -------
    extract(text: str) -> pd.DataFrame
        Extracts basic text features from the input text and
        returns them as a DataFrame.
    """

    name = "basic"

    def extract(self, text: str) -> pd.DataFrame:
        """
        Extracts basic text features from the input text.

        Parameters
        ----------
        text : str
            The input text from which to extract features.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the extracted text features.
        """
        tokens = tokenize(text, self.language)

        features = {
            "word_count": len(tokens),
            "char_count": len(text),
            "punctuation_count": sum(1 for ch in text if ch in string.punctuation),
            "avg_word_length": (
                sum(len(t) for t in tokens) / len(tokens) if tokens else 0.0
            ),
            "token_char_ratio": len(tokens) / max(len(text), 1),
            "short_word_ratio": (
                sum(1 for t in tokens if len(t) <= 3) / max(len(tokens), 1)
            ),
        }

        return pd.DataFrame([features])
