import pandas as pd

from speech_analysis.text.basic_features import BasicTextFeatureExtractor
from speech_analysis.text.enums import TextFeatureGroupEnum
from speech_analysis.text.lexical_features import LexicalFeatureExtractor
from speech_analysis.text.psycholinguistic_features import (
    PsycholinguisticFeatureExtractor,
)
from speech_analysis.utils.enums import LanguageEnum

TEXT_EXTRACTOR_REGISTRY: dict[TextFeatureGroupEnum, type] = {
    TextFeatureGroupEnum.BASIC: BasicTextFeatureExtractor,
    TextFeatureGroupEnum.LEXICAL: LexicalFeatureExtractor,
    TextFeatureGroupEnum.PSYCHOLINGUISTIC: PsycholinguisticFeatureExtractor,
}


class TextFeatureExtractor:
    """
    High-level text feature extractor.

    Orchestrates multiple text feature extractors and returns
    a single-row DataFrame per text input.
    """

    def __init__(
        self,
        feature_groups: list[TextFeatureGroupEnum] | None = None,
        language: LanguageEnum = LanguageEnum.ES,
    ) -> None:
        self.feature_groups = (
            feature_groups if feature_groups is not None else TextFeatureGroupEnum.all()
        )
        self.language = language

        self.extractors = [
            TEXT_EXTRACTOR_REGISTRY[group](language) for group in self.feature_groups
        ]

    def _load_text(self, text: str) -> str | None:
        """
        Loads the text specific from the DataFrame.

        Parameters
        ----------
        text : str
            The text to extract the features.

        Returns
        -------
        text : str | None
            The correct type with None if there is no avaialble transcription.
        """
        if pd.isna(text):
            return None

        if not isinstance(text, str):
            return None

        text = text.strip()

        if text == "":
            return None

        return text

    def extract(
        self,
        text: str,
        source: str | None = None,
    ) -> pd.DataFrame:
        """
        Extract features from a text string.

        Parameters
        ----------
        text : str
            Input text.
        source : str, optional
            Optional identifier for the text (e.g. filename, id).

        Returns
        -------
        pd.DataFrame
            Single-row DataFrame with extracted features.
        """
        dfs = []

        for extractor in self.extractors:
            df_feat = extractor.extract(text)

            if df_feat is None or df_feat.empty:
                continue

            dfs.append(df_feat)

        if not dfs:
            return pd.DataFrame([{}])

        features = pd.concat(dfs, axis=1)
        if source is not None:
            features.insert(0, "source", source)

        return features

    def extract_from_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str,
        id_column: str | None = None,
        drop_text: bool = False,
        prefix: str | None = "text_",
    ) -> pd.DataFrame:
        """
        Extract text features from a dataframe and return the same dataframe
        enriched with the extracted features.

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe.
        text_column : str
            Column containing the text.
        id_column : str, optional
            Column used as unique identifier.
        drop_text : bool, optional
            Whether to drop the original text column.
        prefix : str, optional
            Prefix added to feature columns.

        Returns
        -------
        pd.DataFrame
            Enriched dataframe.
        """
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found.")

        df_out = df.copy()

        feature_rows: list[pd.DataFrame] = []

        valid_indices = []
        feature_rows = []

        for idx, row in enumerate(df_out.itertuples(index=False)):
            raw_text = getattr(row, text_column)
            text = self._load_text(raw_text)

            if text is None:
                continue

            features = self.extract(text)
            feature_rows.append(features)
            valid_indices.append(idx)

        features_df = pd.concat(feature_rows, ignore_index=True)

        # Optional prefix to avoid column collisions
        if prefix:
            features_df = features_df.rename(
                columns={
                    col: f"{prefix}{col}"
                    for col in features_df.columns
                    if col != "source"
                }
            )

        # Align indices and concat
        features_df = pd.concat(feature_rows, ignore_index=True)

        df_valid = df_out.iloc[valid_indices].reset_index(drop=True)

        features_df.index = df_valid.index

        df_out = pd.concat(
            [df_valid, features_df.drop(columns=["source"], errors="ignore")],
            axis=1,
        )

        if drop_text:
            df_out = df_out.drop(columns=[text_column])

        return df_out
