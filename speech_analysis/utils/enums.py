from enum import StrEnum, auto


class CorrelationsEnums(StrEnum):
    """Class to deal with different correlations."""

    PEARSON = auto()
    SPEARMAN = auto()
    KENDALL = auto()


class DataTypesEnum(StrEnum):
    """Available data types to extract."""

    CSV = auto()
    JSON = auto()
    SQL = auto()
    EXCEL = auto()
    OTHER = auto()


class TextFeatureType(StrEnum):
    """Available text feature extraction modes."""

    BASIC = auto()
    LEXICAL = auto()
    LIWC_SIM = auto()


class LanguageEnum(StrEnum):
    """Available languages to train."""

    CA = auto()  # Catalan
    ES = auto()  # Spanish
    EN = auto()  # English
    EU = auto()  # Euskera
    PT = auto()  # Portugues


class TaskEnum(StrEnum):
    """Types of training ML tasks."""

    REGRESSION = auto()
    CLASSIFICATION = auto()


class RegressionModelEnum(StrEnum):
    """Types of regression accepted models."""

    LINEAR = auto()
    RIDGE = auto()
    RANDOM_FOREST = auto()
    GRADIENT_BOOSTING = auto()


class ClassificationModelEnum(StrEnum):
    """Types of classification accepted models."""

    LOGISTIC = auto()
    RANDOM_FOREST = auto()
    GRADIENT_BOOSTING = auto()
    SVM = auto()


class SplitStrategyEnum(StrEnum):
    """Types of splitting strategies."""

    RANDOM = auto()
    GROUP_BY_PARTICIPANT = auto()
