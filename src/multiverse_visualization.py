import pandas as pd
def drop_highly_correlated(df: pd.DataFrame, threshold: float, columns_range: list[str] | None = None):
    
    """
    Drop columns from a DataFrame that are highly correlated above a given threshold.

    This function computes the Pearson pairwise correlation between the specified columns
    (or all numeric columns if none are specified). For each pair of columns with an 
    absolute correlation greater than the threshold, the second column in the pair is dropped.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    threshold : float
        Correlation threshold (0 < threshold <= 1). Columns with correlation above this 
        threshold are considered redundant.
    columns_range : list of str, optional
        List of column names to consider. If None, all numeric columns are used.

    Returns
    -------
    df_reduced : pd.DataFrame
        DataFrame with highly correlated columns removed.
    remaining_columns : list of str
        List of the retained column names.
    """
    # Subset correlation matrix to selected columns, or use all numeric columns
    if columns_range is not None:
        corr_matrix = df[columns_range].corr(method="pearson")
    else:
        corr_matrix = df.corr(method="pearson")

    # Set to keep track of columns to be removed
    columns_to_drop = set()

    # Iterate over the upper triangle of the correlation matrix
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            # If correlation exceeds threshold, mark the second column for removal
            if abs(corr_matrix.iloc[i, j]) > threshold:
                colname = corr_matrix.columns[j]
                columns_to_drop.add(colname)

    # Drop the marked columns
    df_reduced = df.drop(columns=columns_to_drop)
    remaining_columns = [col for col in corr_matrix.columns if col not in columns_to_drop]

    # Log information on dropped columns
    print(f"Removed {len(columns_to_drop)} columns: {sorted(columns_to_drop)}")

    return df_reduced, remaining_columns