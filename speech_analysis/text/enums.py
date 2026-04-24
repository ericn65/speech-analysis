from enum import StrEnum, auto


class TextFeatureGroupEnum(StrEnum):
    """Enumeration of text feature groups."""

    BASIC = auto()
    LEXICAL = auto()
    PSYCHOLINGUISTIC = auto()

    @classmethod
    def all(cls) -> list["TextFeatureGroupEnum"]:
        """Return a list of all enum members."""
        return list(cls)
