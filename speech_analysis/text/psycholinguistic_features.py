import pandas as pd
from nltk.stem import SnowballStemmer

from speech_analysis.config.config import DEFAULT_PSYCHOLINGUISTIC_CATEGORIES
from speech_analysis.text.base_extractor import BaseTextFeatureExtractor
from speech_analysis.text.utils import tokenize
from speech_analysis.utils.enums import LanguageEnum


class PsycholinguisticFeatureExtractor(BaseTextFeatureExtractor):
    """
    Extract simplified psycholinguistic (LIWC-like) features.

    Notes
    -----
    - This is NOT LIWC.
    - Features are frequency-based and interpretable.
    """

    name = "psycholinguistic"

    def __init__(
        self,
        language: LanguageEnum,
        categories: dict[str, set[str]] | None = None,
    ) -> None:
        super().__init__(language)
        self.categories = categories or DEFAULT_PSYCHOLINGUISTIC_CATEGORIES
        if language == LanguageEnum.ES:
            language_for_snowball = "spanish"
        elif language == LanguageEnum.ES:
            language_for_snowball = "english"
        self.stemmer = SnowballStemmer(language_for_snowball)

        self.stemmed_categories = {
            cat: {self.stemmer.stem(w) for w in vocab}
            for cat, vocab in self.categories.items()
        }

    def extract(self, text: str) -> pd.DataFrame:
        """Extract psycholinguistic features from the input text."""
        tokens = tokenize(text, self.language)
        total_words = len(tokens)

        # Edge case: empty text
        if total_words == 0:
            return pd.DataFrame([{f"{cat}_ratio": 0.0 for cat in self.categories}])

        counts = {cat: 0 for cat in self.categories}

        for token in tokens:
            stem = self.stemmer.stem(token)
            for cat, vocab in self.stemmed_categories.items():
                if stem in vocab:
                    counts[cat] += 1

        features = {
            f"{cat}_ratio": count / total_words for cat, count in counts.items()
        }

        return pd.DataFrame([features])
