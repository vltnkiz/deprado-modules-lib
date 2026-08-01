from sklearn.base import BaseEstimator
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from ml_pipeline.cross_validation.purged_kfold import PurgedKFold


def clfHyperFit(
    feat,
    lbl,
    t1,
    pipe_clf,
    param_grid,
    cv: int = 3,
    bagging: tuple[int, float | None, float] = (0, None, 1.0),
    rndSearchIter: int = 0,
    n_jobs: int = -1,
    pctEmbargo: float = 0,
    **fit_params,
) -> Pipeline | BaseEstimator:
    """
    Hyperparameter tuning with purged K-fold cross-validation and optional bagging.
    Supports both grid search and randomized search.

    Args:
        feat: Feature data (pandas DataFrame)
        lbl: Labels (pandas Series)
        t1: End times for purged K-fold (pandas Series)
        pipe_clf: Sklearn pipeline or classifier
        param_grid: Parameter grid (dict) for GridSearchCV or distributions for RandomizedSearchCV
        cv: Number of cross-validation folds. Defaults to 3.
        bagging: Tuple of (n_estimators, max_samples, max_features). Defaults to (0, None, 1.0).
        rndSearchIter: Number of iterations for randomized search. If 0, uses GridSearchCV. Defaults to 0.
        n_jobs: Number of parallel jobs. -1 means using all processors. Defaults to -1.
        pctEmbargo: Embargo percentage for purged K-fold. Defaults to 0.
        **fit_params: Additional fit parameters (e.g., sample_weight)

    Returns:
        Fitted pipeline or bagging classifier
    """
    scoring = "f1" if set(lbl.values) == {0, 1} else "neg_log_loss"

    inner_cv = PurgedKFold(n_splits=cv, t1=t1, pctEmbargo=pctEmbargo)

    SearchCV = GridSearchCV if rndSearchIter == 0 else RandomizedSearchCV
    search_params = {
        "estimator": pipe_clf,
        "scoring": scoring,
        "cv": inner_cv,
        "n_jobs": n_jobs,
    }

    if rndSearchIter == 0:
        search_params["param_grid"] = param_grid
    else:
        search_params["param_distributions"] = param_grid
        search_params["n_iter"] = rndSearchIter

    search = SearchCV(**search_params)
    best_estimator = search.fit(feat, lbl, **fit_params).best_estimator_

    if bagging[1] is not None and bagging[1] > 0:
        estimator_pipeline = (
            best_estimator
            if isinstance(best_estimator, Pipeline)
            else Pipeline([("estimator", best_estimator)])
        )

        bagged_clf = BaggingClassifier(
            estimator=estimator_pipeline,
            n_estimators=int(bagging[0]),
            max_samples=float(bagging[1]),
            max_features=float(bagging[2]),
            n_jobs=n_jobs,
        )

        last_step_name = estimator_pipeline.steps[-1][0]
        sample_weight_key = f"{last_step_name}__sample_weight"
        bagged_clf.fit(feat, lbl, sample_weight=fit_params.get(sample_weight_key))

        return Pipeline([("bag", bagged_clf)])

    return best_estimator
