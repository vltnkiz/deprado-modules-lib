from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from ml_pipeline.cross_validation.purged_kfold import PurgedKFold


def clfHyperFit(
    feat,
    lbl,
    t1,
    pipe_clf,
    param_grid,
    cv=3,
    bagging: tuple[int, float | None, float] = (0, None, 1.0),
    n_jobs=-1,
    pctEmbargo=0,
    **fit_params,
):
    """
    Hyperparameter tuning with purged K-fold cross-validation and optional bagging.

    Args:
        feat: Feature data
        lbl: Labels
        t1: End times for purged K-fold
        pipe_clf: Sklearn pipeline or classifier
        param_grid: Parameter grid for GridSearchCV
        cv: Number of cross-validation folds
        bagging: Tuple of (n_estimators, max_samples, max_features)
        n_jobs: Number of parallel jobs
        pctEmbargo: Embargo percentage for purged K-fold
        **fit_params: Additional fit parameters

    Returns:
        Fitted pipeline or bagging classifier
    """
    scoring = "f1" if set(lbl.values) == {0, 1} else "neg_log_loss"

    inner_cv = PurgedKFold(n_splits=cv, t1=t1, pctEmbargo=pctEmbargo)
    gs = GridSearchCV(
        estimator=pipe_clf,
        param_grid=param_grid,
        scoring=scoring,
        cv=inner_cv,
        n_jobs=n_jobs,
    )
    best_estimator = gs.fit(feat, lbl, **fit_params).best_estimator_

    if bagging[1] is not None and bagging[1] > 0:
        bagged_clf = BaggingClassifier(
            estimator=Pipeline(best_estimator.steps),
            n_estimators=int(bagging[0]),
            max_samples=float(bagging[1]),
            max_features=float(bagging[2]),
            n_jobs=n_jobs,
        )
        sample_weight_key = f"{best_estimator.steps[-1][0]}__sample_weight"
        bagged_clf.fit(
            feat,
            lbl,
            sample_weight=fit_params.get(sample_weight_key),
        )
        return Pipeline([("bag", bagged_clf)])

    return best_estimator
