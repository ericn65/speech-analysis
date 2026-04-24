from abc import ABC, abstractmethod

import pandas as pd

from speech_analysis.utils.enums import LanguageEnum


class BaseTextFeatureExtractor(ABC):
    """
    Base class for text feature extractors.

    Methods
    -------
    extract(text: str) -> pd.DataFrame
        Extract text features and return a single-row DataFrame.
    """

    name: str

    def __init__(self, language: LanguageEnum = LanguageEnum.EN) -> None:
        self.language = language

    @abstractmethod
    def extract(self, text: str) -> pd.DataFrame:
        """
        Extract text features and return a single-row DataFrame.

        Parameters
        ----------
        text : str
            The input text from which to extract features.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the extracted text features.
        """
        raise NotImplementedError("Subclasses must implement this method.")
