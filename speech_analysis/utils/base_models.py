from abc import ABC, abstractmethod
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.model_selection import GridSearchCV


class BaseMLModel(ABC):
    """
    Abstract model for Base ML models.

    Parameters
    ----------
    use_grid_search : bool
        Ensure that the models uses optimization if needed. Default is True.
    cv : int
        Cross validation on training. Default 5.
    scoring : str
        Method to score and evaluate the model. Default None.
    n_jobs : int
        Number of jobs for the training. Default -1.
    use_class_weight : bool
        Usage of balancing data strategies.
    """

    name: str
    task: str

    def __init__(
        self,
        use_grid_search: bool = True,
        cv: int = 5,
        scoring: str | None = None,
        n_jobs: int = -1,
        use_class_weight: bool = False,
    ):
        self.use_grid_search = (use_grid_search,)
        self.cv = cv
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.use_class_weight = use_class_weight

    @abstractmethod
    def estimator(self) -> BaseEstimator:
        """Base estimator sklearn compatible."""

    @abstractmethod
    def param_grid(self) -> dict[str, list[Any]]:
        """GridSearch Parameter grid."""

    def param_grid_with_prefix(self, prefix: str) -> dict:
        """Defines the prefix for the param grid."""
        return {f"{prefix}__{k}": v for k, v in self.param_grid().items()}

    def build(self) -> BaseEstimator:
        """Builds the model with gridsearch."""
        model = self.estimator()

        if not self.use_grid_search or not self.param_grid():
            return model

        return GridSearchCV(
            estimator=model,
            param_grid=self.param_grid(),
            cv=self.cv,
            scoring=self.scoring,
            n_jobs=self.n_jobs,
            refit=True,
        )
