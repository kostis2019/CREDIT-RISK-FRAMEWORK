import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# load input file

def input_load(settings, year_start, year_end, columns_to_use=None):

    file_path = settings.INPUT_FILE_PATHS

    if settings.INPUT_FILE_FORMAT == "csv":
        df = _load_csv(settings, columns_to_use)

    elif settings.INPUT_FILE_FORMAT == "excel":
        df = _load_excel(settings)

    else:
        raise ValueError(
            f"Unsupported input format: {settings.INPUT_FILE_FORMAT}"
        )

    # Filter country
    df = df[df[settings.COUNTRY_COLUMN] == settings.COUNTRY]

    # Filter product, if applicable
    if settings.PRODUCT_COLUMN is not None:
        df = df[df[settings.PRODUCT_COLUMN] == settings.PRODUCT]

    # Drop empty columns
    if settings.DROP_EMPTY_COLUMNS:
        df = df.dropna(axis=1, how="all")

    # Drop selected columns
    if settings.DROP_COLUMNS:
        df = df.drop(columns=settings.DROP_COLUMNS)

    # Ensure date column is datetime
    df[settings.COLUMN_DATE] = pd.to_datetime(df[settings.COLUMN_DATE], errors="raise")

    # Create year column
    df[settings.COLUMN_YEAR] = df[settings.COLUMN_DATE].dt.year

    # Filter years
    df = df[(df[settings.COLUMN_YEAR] >= year_start) & (df[settings.COLUMN_YEAR] <= year_end)]

    # Sort columns
    df = df[sorted(df.columns)]

    return df

# load input file: csv

def _load_csv(settings, columns_to_use=None):

    converters = {
        "LiabilitiesTotal": lambda x: float(x) if str(x).replace('.', '', 1).isdigit() else np.nan,
        "MonthlyPaymentDay": lambda x: int(x) if str(x).isdigit() else pd.NA
    }

    chunks = []

    for file_path in settings.INPUT_FILE_PATHS:

        for chunk in pd.read_csv(
            file_path,
            sep=";",
            usecols=columns_to_use,
            converters=converters,
            parse_dates=[
                "LoanApplicationStartedDate",
                "LoanDate",
                "FirstPaymentDate",
                "DefaultDate"
            ],
            chunksize=100_000,
            low_memory=False
        ):
            chunks.append(chunk)

    if not chunks:
        raise ValueError("ERROR: No data was loaded from the CSV file(s).")

    df = pd.concat(chunks, ignore_index=True)

    return df

# load input file: excel

def _load_excel(settings):

    datasets = []

    for file_path in settings.INPUT_FILE_PATHS:
        df = pd.read_excel(file_path)
        datasets.append(df)

    if not datasets:
        raise ValueError("ERROR: No data was loaded from the Excel file(s).")

    df = pd.concat(datasets, ignore_index=True)

    return df

# split train/test/oot datasets

def time_split(df, date_column, windows, target, features_excl=None, verbose=True,):

        if features_excl is None:
            features_excl = []

        splits = {}

        feature_cols = [
            c for c in df.columns
            if c not in features_excl + [target] + [date_column]
        ]

        for name, (start_year, end_year) in windows.items():

            mask = (
                (df[date_column] >= start_year) &
                (df[date_column] <= end_year)
            )

            df_split = df.loc[mask].copy()

            splits[name] = {
                "df": df_split,
                "X": df_split[feature_cols],
                "y": df_split[target],
                "years": (start_year, end_year),
                "n_rows": len(df_split),
                "default_rate": df_split[target].mean(),
            }

        if verbose:

            print("\n" + "=" * 60)
            print("SPLIT SUMMARY")
            print("=" * 60)

            for name, split in splits.items():

                print(f"\n{name.upper()}")
                print(f"Years        : {split['years'][0]} - {split['years'][1]}")
                print(f"Shape (X, y) : {split['X'].shape}, {split['y'].shape}")

                print("\nYear distribution")
                print(split["df"][date_column].value_counts().sort_index())

                print(f"\nTarget mean : {split['y'].mean():.4f}")
                print("-" * 60)

        return splits

# transformer: replace -1s

class ReplaceMinusOne(BaseEstimator, TransformerMixin):

    def __init__(self, verbose=False):
        self.verbose = verbose

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        if self.verbose:
            for col in X.columns:

                n_numeric = (X[col] == -1).sum()
                n_string  = (X[col] == "-1").sum()
                n_total   = n_numeric + n_string

                if n_total > 0:
                    print(f"{col}: replacing {n_total:,} values of -1 with NaN")

        X = X.replace(-1, np.nan)
        X = X.replace("-1", np.nan)

        return X

# make homogeneous LGD-EAD portfolio

def make_homogeneous_portfolio(
    df,
    ead_col,
    lgd_col,
    pd_threshold,
    ead_result_col="EAD_hom",
    lgd_result_col="LGD_hom"
):
    """
    Create a homogeneous approved portfolio while preserving
    total EAD and baseline Expected Loss.

    Approval criterion: PD <= pd_threshold.
    Original PD heterogeneity is retained.
    """

    # Select approved portfolio
    result = df.loc[df["PD"] <= pd_threshold].copy()

    if result.empty:
        raise ValueError("No observations satisfy the PD threshold.")

    # Original approved portfolio characteristics
    n = len(result)
    total_ead = result[ead_col].sum()

    baseline_el = (
        result["PD"] *
        result[ead_col] *
        result[lgd_col]
    ).sum()

    # Homogeneous EAD
    ead_const = total_ead / n

    # Homogeneous LGD calibrated to preserve baseline EL
    pd_sum = result["PD"].sum()

    if ead_const <= 0 or pd_sum <= 0:
        raise ValueError("Cannot calibrate homogeneous LGD.")

    lgd_const = baseline_el / (ead_const * pd_sum)

    if not 0 <= lgd_const <= 1:
        raise ValueError(
            f"Calibrated LGD ({lgd_const:.4f}) "
            "is outside the valid range [0, 1]."
        )

    # Assign homogeneous values
    result[ead_result_col] = ead_const
    result[lgd_result_col] = lgd_const

    return result