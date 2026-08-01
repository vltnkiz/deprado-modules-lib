def get_purge_mask(train_starts, train_ends, grp_start, grp_end):
    """
    Returns boolean mask of train samples that overlap a test window [grp_start, grp_end].
    Three overlap cases (De Prado, Snippet 7.1):
    - df0: train starts within test
    - df1: train ends within test
    - df2: train envelops test
    """
    df0 = (train_starts >= grp_start) & (train_starts <= grp_end)
    df1 = (train_ends >= grp_start) & (train_ends <= grp_end)
    df2 = (train_starts <= grp_start) & (train_ends >= grp_end)
    return df0 | df1 | df2


def get_embargo_mask(train_starts, grp_end, embargo_td):
    """
    Returns boolean mask of train samples starting within embargo window after test end.
    (De Prado, Snippet 7.2)
    """
    return (train_starts > grp_end) & (train_starts <= grp_end + embargo_td)
