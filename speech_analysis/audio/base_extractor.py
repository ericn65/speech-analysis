from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BaseAudioFeatureExtractor(ABC):
    """
    Abstract base class for audio feature extractors.

    Methods
    -------
    extract(signal: np.ndarray, sample_rate: int) -> pd.DataFrame
        Extract audio features from the given signal.
    """

    @abstractmethod
    def extract(self, signal: np.ndarray, sample_rate: int) -> pd.DataFrame:
        """
        Extract audio features from the given signal.

        Parameters
        ----------
        signal : np.ndarray
            The audio signal from which to extract features.
        sample_rate : int
            The sample rate of the audio signal.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the extracted audio features.
        """
        raise NotImplementedError("Subclasses must implement this method.")
