import logging
from pathlib import Path

import librosa
import pandas as pd
import soundfile as sf

from speech_analysis.audio.acoustic_features import AcousticFeatureExtractor
from speech_analysis.audio.enums import AudioFeatureGroupEnum
from speech_analysis.audio.frequency_features import FrequencyFeatureExtractor
from speech_analysis.audio.temporal_features import TemporalFeatureExtractor
from speech_analysis.audio.voice_quality_extractor import VoiceQualityFeatureExtractor

logger: logging.Logger = logging.getLogger(__name__)

EXTRACTOR_REGISTRY: dict[AudioFeatureGroupEnum, type] = {
    AudioFeatureGroupEnum.ACOUSTIC: AcousticFeatureExtractor,
    AudioFeatureGroupEnum.FREQUENCY: FrequencyFeatureExtractor,
    AudioFeatureGroupEnum.TEMPORAL: TemporalFeatureExtractor,
    AudioFeatureGroupEnum.VOICE_QUALITY: VoiceQualityFeatureExtractor,
}


class AudioFeatureExtractor:
    """
    High-level audio feature extractor that combines multiple feature extractors.

    Orchestrates multiple audio feature extractors to provide a comprehensive set of
    audio features. It returns a single-row DataFrame per audio input.
    """

    def __init__(
        self,
        feature_groups: list[AudioFeatureGroupEnum] | None = None,
        sample_rate: int | None = None,
        base_path: str | Path | None = None,
        mono_strategy: str = "mean",  # "mean" | "left" | "right"
    ) -> None:
        self.feature_groups = (
            feature_groups
            if feature_groups is not None
            else AudioFeatureGroupEnum.all()
        )
        self.sample_rate = sample_rate
        self.base_path = Path(base_path) if base_path else None
        self.mono_strategy = mono_strategy

        self.extractors = [EXTRACTOR_REGISTRY[group]() for group in self.feature_groups]

    def _resolve_audio_path(self, audio_ref: str | Path) -> Path:
        """
        Resolve the full path to an audio file.

        Parameters
        ----------
        audio_ref : str | Path
            The reference to the audio file, which can be absolute or relative.

        Returns
        -------
        Path
            The resolved full path to the audio file.
        """
        audio_ref = Path(audio_ref)

        if audio_ref.is_absolute():
            path = audio_ref
        elif self.base_path:
            path = self.base_path / audio_ref
        else:
            path = audio_ref

        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        return path

    def _load_audio(self, path: Path) -> tuple:
        """
        Generic audio loading for any kind of data.

        Parameters
        ----------
        path : Path
            The path to the audio to read.

        Returns
        -------
        tuple
            A tuple with the signal and the sample rate.
        """
        signal, sr = sf.read(path, always_2d=False)

        if signal.ndim == 2:
            if self.mono_strategy == "mean":
                signal = signal.mean(axis=1)
            elif self.mono_strategy == "left":
                signal = signal[:, 0]
            elif self.mono_strategy == "right":
                signal = signal[:, 1]
            else:
                raise ValueError(f"Invalid mono_Strategy: {self.mono_strategy}")

        signal = signal.astype("float64", copy=False)

        if self.sample_rate is not None and sr != self.sample_rate:
            signal = librosa.resample(signal, orig_sr=sr, target_sr=self.sample_rate)
            sr = self.sample_rate

        return signal, sr

    def _extract(
        self,
        signal,
        sample_rate: int,
        source: str | None = None,
    ) -> pd.DataFrame:
        """
        Extract audio features from a signal.

        Parameters
        ----------
        signal : np.ndarray
            The audio signal from which to extract features.
        sample_rate : int
            The sample rate of the audio signal.
        source : str | None, optional
            An optional source identifier for the audio signal.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the extracted audio features.
        """
        dfs = []

        for extractor in self.extractors:
            df = extractor.extract(signal, sample_rate)
            dfs.append(df)

        features = pd.concat(dfs, axis=1)

        if source is not None:
            features.insert(0, "source", source)

        return features

    def extract_from_array(
        self,
        signal,
        sample_rate: int,
        source: str | None = None,
    ) -> pd.DataFrame:
        """
        Extract audio features from a numpy array.

        Parameters
        ----------
        signal : np.ndarray
            The audio signal from which to extract features.
        sample_rate : int
            The sample rate of the audio signal.
        source : str | None, optional
            An optional source identifier for the audio signal.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the extracted audio features.
        """
        return self._extract(signal, sample_rate, source=source)

    def extract_from_file(self, path: str | Path) -> pd.DataFrame:
        """
        Extract audio features from an audio file using SoundFile.

        Parameters
        ----------
        path : str | Path
            The path to the audio file.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the extracted audio features.
        """
        path = Path(path)

        signal, sr = self._load_audio(path)

        return self._extract(signal, sr, source=path.name)

    def extract_from_folder(
        self,
        folder: str | Path,
        extensions: tuple[str, ...] = (".wav", ".mp3"),
    ) -> pd.DataFrame:
        """
        Extract audio features from all audio files in a folder.

        Parameters
        ----------
        folder : str | Path
            The path to the folder containing audio files.
        extensions : tuple[str, ...], optional
            A tuple of file extensions to consider as audio files.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the extracted audio features from all files.
        """
        folder = Path(folder)

        dfs = []
        for path in folder.iterdir():
            if path.suffix.lower() in extensions:
                df = self.extract_from_file(path)
                dfs.append(df)

        return pd.concat(dfs, ignore_index=True)

    def extract_from_dataframe(
        self,
        df: pd.DataFrame,
        audio_column: str,
        id_column: str | None = None,
        prefix: str = "audio_",
    ) -> pd.DataFrame:
        """
        Extract audio features for each row in a dataframe.

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe.
        audio_column : str
            Column containing audio file references.
        id_column : str, optional
            Identifier column.
        prefix : str
            Prefix for generated feature columns.

        Returns
        -------
        pd.DataFrame
            DataFrame enriched with audio features.
        """
        rows: list[pd.DataFrame] = []
        valid_indices: list[int] = []

        for idx, row in df.iterrows():
            try:
                audio_ref = row[audio_column]
                audio_path = self._resolve_audio_path(audio_ref)

                signal, sample_rate = self._load_audio(audio_path)

                features = self._extract(signal, sample_rate)
                features = features.add_prefix(prefix)

                if id_column:
                    features[id_column] = row[id_column]

                rows.append(features)
                valid_indices.append(idx)

            except Exception as e:
                logger.error(f"⚠️ Fila {idx} omitida - Error: {e}")
                continue

        if not rows:
            raise ValueError("No se pudo procesar ningún archivo de audio")

        features_df = pd.concat(rows, ignore_index=True)
        df_valid = df.loc[valid_indices].reset_index(drop=True)

        if id_column:
            df_out = df_valid.merge(features_df, on=id_column, how="left")
        else:
            df_out = pd.concat([df_valid, features_df], axis=1)

        return df_out
