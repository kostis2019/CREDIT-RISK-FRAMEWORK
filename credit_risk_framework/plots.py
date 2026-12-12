import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.ticker import FormatStrFormatter
from IPython.display import display
from .utils import display_table

# plot: correlation

def plot_correlation(ds, show_pairs_above=0.8):

    corr = ds.corr()

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar=False,
        annot_kws={"fontsize": 6}
    )

    plt.xticks(rotation=90)
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.show()

    # Correlation pairs above threshold
    print(f"\nCORRELATION PAIRS ABOVE {show_pairs_above}:")
    for i in range(len(corr.columns)):
        for j in range(i):
            if abs(corr.iloc[i, j]) > show_pairs_above:
                print(
                    f"{corr.columns[i]} - {corr.columns[j]}: "
                    f"{corr.iloc[i, j]:.2f}"
                )

# plot: default rate per year

def plot_dr(DR_summary, year_start, year_end, column_year, xlabel="Year"):

    # ==============================
    # PLOT DR PER YEAR
    # ==============================

    DR_summary = DR_summary[(DR_summary[column_year] >= year_start) & (DR_summary[column_year] <= year_end)]

    fig, ax1 = plt.subplots(figsize=(5,4))

    # Bars: number of loans
    ax1.bar(
        DR_summary[column_year],
        DR_summary["num_loans"],
        color="lightskyblue",
        alpha=0.3
    )

    ax1.set_xlabel(xlabel)
    ax1.set_ylabel("Number of Loans")
    ax1.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    # only integer years
    ax1.set_xticks(DR_summary[column_year])

    # Line: default rate
    ax2 = ax1.twinx()
    ax2.plot(
        DR_summary[column_year],
        DR_summary["default_rate"],
        marker="o",
        markersize=8,
        markerfacecolor="limegreen",
        markeredgecolor="limegreen",
        color="limegreen",
        linewidth=2
    )
    ax2.set_ylabel("Default Rate")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

    # annotate default rate
    for x, y in zip(DR_summary[column_year], DR_summary["default_rate"]):
        ax2.text(x+0.3, y, f"{y:.1%}", ha="center", fontsize=11)

    plt.tight_layout()
    plt.show()

    return

# plot: variable vs default rate

def plot_var_vs_dr(variable, x_data, y_data, verbose=False):

    # ==============================
    # PLOT VARIABLE VS DEFAULT RATE
    # ==============================

    # -------- PLOT INPUTS ----------
    input_variable = variable
    df_plot = x_data.copy()
    df_plot["default12"] = y_data

    # ------- USER SETTINGS ---------
    binning_method = "equal"  # options: "quantile", "equal", "none"
    n_bins = 10

    # inspect values
    if verbose:
        print(df_plot[input_variable].describe())

    # -------- BINNING OPTIONS --------------

    if binning_method == "quantile":
        df_plot["bin"] = pd.qcut(
            df_plot[input_variable],
            n_bins,
            duplicates="drop"
        )

    elif binning_method == "equal":
        df_plot["bin"] = pd.cut(
            df_plot[input_variable],
            n_bins
        )

    elif binning_method == "none":
        # no binning → use raw values
        summary = df_plot[[input_variable, "default12"]].copy()
        summary.columns = ["mean_value", "default_rate"]

    else:
        raise ValueError("binning_method must be 'quantile', 'equal', or 'none'")

    # -------- SUMMARIZE (if binned) --------

    if binning_method != "none":
        summary = df_plot.groupby("bin").agg(
            mean_value=(input_variable, "mean"),
            default_rate=("default12", "mean")
        ).reset_index()

    if verbose:
        print(summary)

    # -------- PLOT --------

    plt.figure(figsize=(5,4))

    plt.plot(
        summary["mean_value"],
        summary["default_rate"],
        marker="o",
        markersize=8,
        markerfacecolor="black",
        markeredgecolor="black",
        color="black",
        linewidth=1.8
    )

    plt.xlabel(input_variable)
    plt.ylabel("Default Rate")
    plt.title(f"Default Rate vs {input_variable}")

    plt.grid(True, linestyle="--", linewidth=0.6, alpha=0.7)
    plt.tight_layout()
    plt.show()

# plot: calibration table and plot

def plot_calibration(y_true, pd_pred, dataset_name="", show_cal_table=False, plot_title="Calibration Plot", bins=None):

    # 1. risk table

    # predictions and observations 
    probab = pd_pred # predicted PDs
    target = y_true  # 0/1

    # define bins 
    # a. equal bins:
    #bins = np.linspace(0, 1, 21)
    # b. manual bins:
    if bins == None:
        bins = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    df_eval = pd.DataFrame({
        "probability": probab, # predicted PDs
        "default":     target  # 0/1
    })

    df_eval["prob_bin"] = pd.cut(df_eval["probability"], bins=bins)

    table = (
        df_eval.groupby("prob_bin", observed=False)
        .agg(
            Count=("default", "count"),
            Defaults=("default", "sum"),
            Avg_PD=("probability", "mean")
        )
    )

    # Observed default rate
    table["Observed_Default_Rate"] = table["Defaults"] / table["Count"]

    # Confidence interval (95%)
    table["CI_std"] = np.sqrt(table["Observed_Default_Rate"] * (1 - table["Observed_Default_Rate"]) / table["Count"])

    # high and low
    table["CI_lower"] = table["Observed_Default_Rate"] - 1.96 * table["CI_std"]
    table["CI_upper"] = table["Observed_Default_Rate"] + 1.96 * table["CI_std"]

    # clean up (avoid negatives or >1)
    table["CI_lower"] = table["CI_lower"].clip(lower=0)
    table["CI_upper"] = table["CI_upper"].clip(upper=1)

    # Share of portfolio (BY NUMBER OF LOANS)
    table["Share_of_Portfolio"] = table["Count"] / table["Count"].sum()

    # show table
    table = table.reset_index()
    if (show_cal_table is True):
        display_table(table)

    # save table:
    # table.to_csv("calibration_table.csv", index=False)

    print("-" * 40)

    # 2. plot

    # Bin centers from interval
    bin_centers = [interval.mid for interval in table["prob_bin"]]

    fig, ax = plt.subplots(figsize=(5,4)) # i do this to: 1. show figure 2. return figure

    # Calibration lines:
    ax.plot(bin_centers, table["Avg_PD"],                color='lightskyblue', marker='o', label="Avg. Predicted PD")
    ax.plot(bin_centers, table["Observed_Default_Rate"], color='limegreen',    marker='o', label="Observed DR")
    ax.plot([0,max(bins)],[0,max(bins)],'--',            color='black',                    label="Perfect Calibration")

    # Confidence interval shading:
    ax.fill_between(
        bin_centers,
        table["CI_lower"],
        table["CI_upper"],
        color='limegreen',
        alpha=0.2,
        label="95% CI (Observed DR)"
    )

    ax.set_xlabel("PD Bin")
    ax.set_ylabel("PD,DR")
    ax.set_title(plot_title)
    ax.legend(fontsize=8)
    # -> set ticks to bin edges
    ax.set_xticks(bins)
    # -> add vertical grid aligned with bins
    ax.grid(axis='x', linestyle='-', alpha=0.5)
    # -> add horizontal grid 
    ax.grid(axis='y', linestyle='-', alpha=0.5)
    # optional: rotate labels if crowded
    #ax.set_xticklabels(bins, rotation=45)
    # optional: make plot square
    ax.set_xlim(0, max(bins))
    ax.set_ylim(0, max(bins))
    ax.set_aspect("equal", adjustable="box")

    # apply slide style 
    from .utils import apply_slide_style
    apply_slide_style(ax)

    # show plot now!
    plt.tight_layout()
    display(fig)
    plt.close(fig)

    print("-" * 40)

    return

# plot: default capture curve

def plot_default_capture_curve(y_true, models, show=True):

    results = {}

    for name, pd_pred in models.items():

        # Create DataFrame
        df = pd.DataFrame({
            "y_true": y_true,
            "y_pred": pd_pred
        })

        # Sort by predicted PD (highest risk first)
        df = df.sort_values(by="y_pred", ascending=False).reset_index(drop=True)

        # Cumulative population %
        df["cum_population"] = np.arange(1, len(df)+1) / len(df)

        # Cumulative defaults captured
        df["cum_defaults"] = df["y_true"].cumsum()

        # Total defaults
        total_defaults = df["y_true"].sum()

        # Avoid division by zero
        df["cum_default_rate"] = df["cum_defaults"] / total_defaults if total_defaults > 0 else 0

        # save
        results[name] = {
            "cum_population":   df["cum_population"],
            "cum_default_rate": df["cum_default_rate"],
        }

    # Plot

    fig, ax = plt.subplots(figsize=(5, 4))

    colors = [
    "limegreen",
    "mediumseagreen",    
    "forestgreen",
    "seagreen",
    "yellowgreen",
    "olivedrab",
    "darkolivegreen",
    ]

    colors = [
    "#E879F9",
    "#8B5CF6",    
    ]

    for (name, cums), color in zip(results.items(), colors):
        ax.plot(cums["cum_population"], cums["cum_default_rate"], label=name, linewidth=2, color=color)

    # Random baseline (diagonal)
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random", color="lightskyblue")

    ax.set_xlabel("Cumulative % of Population")
    ax.set_ylabel("Cumulative % of Defaults Captured")
    ax.set_title("Default Capture Curve")
    ax.legend()
    ax.grid(True)

    # Apply slide style
    from .utils import apply_slide_style
    apply_slide_style(ax)

    plt.tight_layout()

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig

# plot: EL concentration / PDbins

def plot_el(table_EL, table_EL_x):

    # (bins)
    bins = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    # bin centers from aggregated table
    bin_centers = [interval.mid for interval in table_EL.index]

    # ensure numeric
    y_emp = pd.to_numeric(table_EL["Share_EL"], errors="coerce")
    y_con = pd.to_numeric(table_EL_x["Share_EL"], errors="coerce")

    plt.figure(figsize=(7,5))

    # EL share lines
    plt.plot(
        bin_centers,
        y_emp,
        color="#0A84FF",
        marker="o",
        linewidth=2,
        label="Empirical LGD"
    )

    plt.plot(
        bin_centers,
        y_con,
        color="#5AC8FA",
        marker="o",
        linewidth=2,
        label="Constant LGD (15%)"
    )

    # labels
    plt.xlabel("PD Buckets", fontsize=14)
    plt.ylabel("Share of Portfolio EL", fontsize=14)

    plt.title(
        "Expected Loss Concentration Across PD Buckets",
        fontsize=16,
        pad=15
    )

    # ticks
    plt.xticks(bins, rotation=45)

    # percentage formatting on y-axis
    from matplotlib.ticker import PercentFormatter
    plt.gca().yaxis.set_major_formatter(PercentFormatter(1))

    # grids
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.grid(axis="y", linestyle="--", alpha=0.4)

    # legend
    plt.legend()

    plt.tight_layout()
    plt.show()

# plot: EL heatmap on PD,LGD

def plot_el_heatmap(df):

    df = df.copy()

    ######## create 2D table for heatmap

    # quantile buckets for PD
    df["PD_bin"]  = pd.qcut(df["PD"], 5)

    # fixed buckets for LGD
    lgd_bins = [0, 0.1, 0.3, 0.5, 0.7, 1.0]
    df["LGD_bin"] = pd.cut(df["LossGivenDefault"], bins=lgd_bins)

    # EL total
    total_EL = df["EL"].sum()

    # EL share
    df["EL_share"] = df["EL"] / total_EL

    # 2D table
    heatmap_table = pd.pivot_table(
        df,
        values="EL_share",
        index="LGD_bin",
        columns="PD_bin",
        aggfunc="sum"
    )

    # choose PD labels 1/3?
    pd_labels_1 = [
        f"{max(interval.left,0)*100:.0f}–{interval.right*100:.0f}%"
        for interval in heatmap_table.columns
    ]
    heatmap_table.columns = pd_labels_1

    # choose PD labels 2/3?
    pd_labels_2 = [
        "low","medium-low","medium","medium-high","high"
    ]
    heatmap_table.columns = pd_labels_2
    
    # choose PD labels 3/3?
    pd_labels_3 = [
        "≤10%", "10–12%", "12–15%", "15–20%", "≥20%"
    ]
    heatmap_table.columns = pd_labels_3

    # fix LGD labels
    lg_labels = [
        f"{max(interval.left,0)*100:.0f}–{interval.right*100:.0f}%"
        for interval in heatmap_table.index
    ]
    heatmap_table.index = lg_labels

    print(heatmap_table)

    ############ plot heatmap

    plt.figure(figsize=(5,4))

    im = plt.imshow(
        heatmap_table,
        aspect="auto",
        cmap="Blues",
        vmin=0.01,
        vmax=heatmap_table.values.max()
    )

    cbar = plt.colorbar(
        im,
        label="Share of Portfolio EL"
    )

    cbar.ax.yaxis.set_major_formatter(
        mtick.PercentFormatter(1)
    )

    plt.xticks(
        range(len(heatmap_table.columns)),
        heatmap_table.columns.astype(str),
        rotation=45
    )

    plt.yticks(
        range(len(heatmap_table.index)),
        heatmap_table.index.astype(str),
        rotation=45
    )

    # -------- cell annotations ------------
    for i in range(heatmap_table.shape[0]):
        for j in range(heatmap_table.shape[1]):

            value = heatmap_table.iloc[i,j]

            if pd.notna(value):
            
                color = "white" if value > 0.12 else "black"
                plt.text(
                    j,
                    i,
                    f"{value:.1%}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9
                )

    plt.xlabel("PD Bucket")
    plt.ylabel("LGD Bucket")
    plt.title("Expected Loss Concentration")

    plt.tight_layout()
    plt.show()

# plot: comparison of various calibrations

def plot_calibration_comparison(y_true, pd_pred_raw, pd_pred_1, pd_pred_2, pd_pred_3, label_1='1', label_2='2', label_3='3', title="Recalibration:", show_table=False):

    # inputs: 
    #         y_true        observations
    #         pd_pred_raw   predicted PDs, raw/uncalibrated
    #         pd_pred_1     predicted PDs, calibration 1
    #         pd_pred_2     predicted PDs, calibration 2 
    #         pd_pred_3     predicted PDs, calibration 3

    # 1. risk table

    # observations and predictions 
    target   = y_true      # 0/1
    probab   = pd_pred_raw # predicted PDs (raw)
    probab_1 = pd_pred_1   # predicted PDs (Nr1)
    probab_2 = pd_pred_2   # predicted PDs (Nr2)
    probab_3 = pd_pred_3   # predicted PDs (Nr3)

    # define bins 
    # a. equal bins:
    #bins = np.linspace(0, 1, 21)
    # b. manual bins:
    bins = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0]

    df_eval = pd.DataFrame({
        "probability_raw": probab, # predicted PD raw
        "default":         target, # 0/1
        "probability_1":   probab_1, # predicted PD Nr1
        "probability_2":   probab_2, # predicted PD Nr2
        "probability_3":   probab_3, # predicted PD Nr3
    })

    df_eval["prob_bin"] = pd.cut(df_eval["probability_raw"], bins=bins)

    table = (
        df_eval.groupby("prob_bin", observed=False)
        .agg(
            Count=("default", "count"),
            Defaults=("default", "sum"),
            Avg_PD_1=("probability_1", "mean"),
            Avg_PD_2=("probability_2", "mean"),
            Avg_PD_3=("probability_3", "mean")
        )
    )

    # Observed default rate
    table["Observed_Default_Rate"] = table["Defaults"] / table["Count"]

    # Confidence interval (95%)
    table["CI_std"] = np.sqrt(table["Observed_Default_Rate"] * (1 - table["Observed_Default_Rate"]) / table["Count"])

    # high and low
    table["CI_lower"] = table["Observed_Default_Rate"] - 1.96 * table["CI_std"]
    table["CI_upper"] = table["Observed_Default_Rate"] + 1.96 * table["CI_std"]

    # clean up (avoid negatives or >1)
    table["CI_lower"] = table["CI_lower"].clip(lower=0)
    table["CI_upper"] = table["CI_upper"].clip(upper=1)

    # Share of portfolio (BY NUMBER OF LOANS)
    table["Share_of_Portfolio"] = table["Count"] / table["Count"].sum()

    # display table
    table = table.reset_index()
    if show_table:
        display(table.style.hide(axis="index")) 

    # save table:
    # table.to_csv("calibration_table.csv", index=False)

    print("-" * 40)

    # 2. plot

    # Bin centers from interval
    bin_centers = [interval.mid for interval in table["prob_bin"]]

    fig, ax = plt.subplots(figsize=(6,5)) 

    # Calibration lines:
    ax.plot(bin_centers, table["Avg_PD_1"],              color="#E9C46A", marker='o', label=label_1, linewidth=2.0, markersize=5)
    ax.plot(bin_centers, table["Avg_PD_2"],              color="#FA8072", marker='s', label=label_2, linewidth=2.0, markersize=5)
    ax.plot(bin_centers, table["Avg_PD_3"],              color="#D1495B", marker='D', label=label_3, linewidth=2.0, markersize=5)
    ax.plot(bin_centers, table["Observed_Default_Rate"], color='black'  , marker='X', label="Observed DR   ", linewidth=3.5, markersize=8)
    #ax.plot([0,1],[0,1],'--',                            color='gray'               , label="Perfect Calibration")

    # Confidence interval shading:
    #ax.fill_between(bin_centers, table["CI_lower"], table["CI_upper"], color="#2A9D8F", alpha=0.2, label="95% CI (Observed DR)")

    ax.set_xlabel("PD Bin")
    ax.set_ylabel("Predicted / Observed Default Rate")
    ax.set_title(title)
    ax.legend()
    # -> set ticks to bin edges:
    #ax.set_xticks(bins)
    # -> or set ticks manually:
    ax.set_xticks(np.arange(0, 0.8, 0.1))
    ax.set_yticks(np.arange(0, 0.8, 0.1))
    # -> add vertical grid aligned with bins
    ax.grid(axis='x', linestyle='-', alpha=0.25)
    # -> add horizontal grid 
    ax.grid(axis='y', linestyle='-', alpha=0.25)
    # optional: rotate labels if crowded
    #ax.set_xticklabels(bins, rotation=45)
    # limit plot
    ax.set_xlim(0, 0.75)
    ax.set_ylim(0, 0.75)
    # use percentages
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

    plt.tight_layout()

# plot: observed vs predicted LGDs

def plot_pred_vs_obs_lgd(df_trai, df_test):
    """
    Scatter plot of predicted vs observed LGD for train and test datasets.
    """

    import matplotlib.pyplot as plt

    plt.figure(figsize=(4, 4))

    # Train
    plt.scatter(
        df_trai["LossGivenDefault"],
        df_trai["LGD"],
        alpha=0.2,
        s=10,
        label="Train"
    )

    # Test
    plt.scatter(
        df_test["LossGivenDefault"],
        df_test["LGD"],
        alpha=0.2,
        s=10,
        label="Test"
    )

    # Perfect prediction line
    plt.plot([0, 1], [0, 1], "k--", lw=2)

    plt.xlabel("Observed LGD")
    plt.ylabel("Predicted LGD")
    plt.title("Predicted vs Observed LGD")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()

    plt.show()

# plot: compare LGD distributions

def plot_lgd_distribution_comparison(df):

    df = df.copy()

    # use defaulted cases
    default_col = next((c for c in ["default12", "num__default12"] if c in df.columns), None)
    if default_col is not None:
        df = df.loc[df[default_col] == 1]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 3),
        constrained_layout=True
    )

    ax1 = axes[0]
    ax2 = axes[1]

    ### LEFT PLOT

    # lgd bins
    bins = np.arange(0, 1.05, 0.05)   # 0%, 5%, ..., 100%

    # estimated
    est_counts, edges = np.histogram(df["LGD"], bins=bins)
    est_counts = est_counts / est_counts.sum()
    # realised
    rea_counts, _     = np.histogram(df["LossGivenDefault"], bins=bins)
    rea_counts = rea_counts / rea_counts.sum()

    # bin centers
    centers = (edges[:-1] + edges[1:]) / 2

    # bar width (bins are 0.05 wide)
    width = 0.02  
    # estimated
    ax1.bar(centers + width/2, est_counts, width=width, color='red'  , label="Estimated")
    # realised
    ax1.bar(centers - width/2, rea_counts, width=width, color='black', label="Realised")
    # realised LGD=0 (recovered)
    ax1.annotate("Full Recovery", xy=(centers[0], rea_counts[0]), xytext=(0.05, 0.82), arrowprops=dict(arrowstyle="->", color="black"), fontsize=9, color='black')
    # estimated LGD=0 (recovered)
    ax1.annotate("Full Recovery", xy=(centers[0], est_counts[0]), xytext=(0.05, 0.76), arrowprops=dict(arrowstyle="->", color="red"), fontsize=9, color='red')
    
    ax1.set_xlabel("LGD")
    ax1.set_ylabel("Share of Defaulted Loans")
    ax1.set_title("LGD Distribution")
    ax1.set_ylim([0,1])
    ax1.set_xticks(np.arange(0, 1.1, 0.1))
    ax1.grid(alpha=0.3)
    ax1.legend()

    ### RIGHT PLOT

    # use amount column
    amount_col = next((c for c in ["Amount", "num__Amount"] if c in df.columns), None)
    if amount_col is None:
        print('Amount column not found...')

    # exposure bands
    bands       = [0, 1000, 2500, 5000, 7500, 10000, 20000, np.inf]
    band_labels = ["0–1k", "1–2.5k", "2.5–5k", "5–7.5k", "7.5–10k", "10–20k", ">20k"]

    df["amount_bin"] = pd.cut(df[amount_col], bins=bands, labels=band_labels, include_lowest=True)

    summary = (
    df.groupby("amount_bin", observed=False)
      .agg(
          est=("LGD", "mean"),
          rea=("LossGivenDefault", "mean"),
          counts=(amount_col, "count"),
      )
      .reset_index()
    )

    # estimated
    ax2.plot(summary["amount_bin"], summary["est"], color="red"  , marker="o", linewidth=2, label="Estimated")
    # realised
    ax2.plot(summary["amount_bin"], summary["rea"], color="black", marker="s", linewidth=2, label="Realised")
    # obs counts
    for i, n in enumerate(summary["counts"]):
        if n:
            ax2.text(i, 0.05, f"n={n}", ha="center", va="bottom", fontsize=7, color="black")

    ax2.set_xlabel("Exposure Band")
    ax2.set_ylabel("Average LGD")
    ax2.set_title("Mean LGD Across Exposure Bands")
    ax2.set_ylim([0,1])
    ax2.grid(alpha=0.3)
    ax2.legend()

    ### FINALLY

    plt.show()

# variable vs LGD

def plot_var_vs_lgd(df, variable):

    # only defaults
    df = df.loc[df["default12"] == 1]

    # LGD mean, LGD=0, LGD>0
    summary = (
        df.groupby(variable, observed=False)
        .agg(
            count    =("LossGivenDefault", "count"),
            LGD_mean =("LossGivenDefault", "mean"),
            LGD_zero =("LossGivenDefault", lambda x: (x == 0).sum()),
            LGD_posi =("LossGivenDefault", lambda x: (x > 0).sum()),
        )
        .reset_index()
    )
    summary["Recovery(%)"] = 100 * summary["LGD_zero"]/summary["count"]
    summary = summary.rename(columns={"LGD_mean": "LGD(mean)", "LGD_zero": "LGD=0", "LGD_posi": "LGD>0"})

    display(summary.style.format({
        "LGD(mean)": "{:.3f}",
        "Recovery(%)": "{:.3f}"
    }))

# variable min,mean,max across years

def plot_variable_explore(ds, variable, column_year, breaks=[]):

    tmp = ds
    summary = tmp.groupby(column_year)[variable].describe()[["min", "mean", "max"]]

    plt.figure(figsize=(9, 2))

    plt.fill_between(
        summary.index,
        summary["min"],
        summary["max"],
        color='gray',
        alpha=0.2,
        label="Min–Max range"
    )

    plt.plot(summary.index, summary["mean"], marker="o", linewidth=2, label="Mean", color='black')

    for x, y in zip(summary.index, summary["mean"]):
        plt.annotate(
            f"{y:.2f}",
            (x, y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8
        )

    for x in breaks:
        plt.axvline(x, color="gray", linestyle="--", alpha=0.7)

    plt.ylabel(variable)
    plt.xlabel(column_year)
    plt.grid(alpha=0.3)
    plt.ylim([0,1])
    plt.legend()

# plot: EL,CAP heatmap on PD,LGD

def plot_heatmap(df, variable, column_lgd, show=True):

    print('selected variable: ', variable)

    # settings for plotting
    variables = {
    "EL": {
        "title": 'Expected Loss Concentration',
        "cmap" : "Blues",
        "label": "Share of Portfolio EL",
    },
    "CAP": {
        "title": 'Capital Concentration',
        "cmap" : "Purples",
        "label": "Share of Portfolio Capital",
    },
    }

    ######## create 2D table for heatmap

    # quantile buckets for PD
    df["PD_bin"]  = pd.qcut(df["PD"], 5)

    # fixed buckets for LGD
    lgd_bins = [0, 0.1, 0.3, 0.5, 0.7, 1.0]
    df["LGD_bin"] = pd.cut(df[column_lgd], bins=lgd_bins)

    # VARIABLE total
    total_variable = df[variable].sum()

    # EL share
    df["Share"] = df[variable] / total_variable

    # look
    #print(df.head())

    # 2D table
    heatmap_table = pd.pivot_table(
        df,
        values="Share",
        index="LGD_bin",
        columns="PD_bin",
        aggfunc="sum"
    )

    # choose PD labels 1/3?
    pd_labels_1 = [
        f"{max(interval.left,0)*100:.0f}–{interval.right*100:.0f}%"
        for interval in heatmap_table.columns
    ]
    heatmap_table.columns = pd_labels_1
    # look
    #print(heatmap_table)

    # choose PD labels 2/3?
    pd_labels_2 = [
        "low","medium-low","medium","medium-high","high"
    ]
    heatmap_table.columns = pd_labels_2
    #print(heatmap_table)
    
    # choose PD labels 3/3?
    pd_labels_3 = [
        "≤10%", "10–12%", "12–15%", "15–20%", "≥20%"
    ]
    heatmap_table.columns = pd_labels_3

    # fix LGD labels
    lg_labels = [
        f"{max(interval.left,0)*100:.0f}–{interval.right*100:.0f}%"
        for interval in heatmap_table.index
    ]
    heatmap_table.index = lg_labels

    if show:
        print(heatmap_table)

    ############ plot heatmap

    fig, ax = plt.subplots(figsize=(5, 4))

    im = ax.imshow(
        heatmap_table,
        aspect="auto",
        cmap=variables[variable]["cmap"],
        vmin=0.01,
        vmax=heatmap_table.values.max()
    )

    cbar = fig.colorbar(
        im,
        ax=ax,
        label=variables[variable]["label"]
    )

    cbar.ax.yaxis.set_major_formatter(
        mtick.PercentFormatter(1)
    )

    ax.set_xticks(
        range(len(heatmap_table.columns)),
        heatmap_table.columns.astype(str),
        rotation=45
    )

    ax.set_yticks(
        range(len(heatmap_table.index)),
        heatmap_table.index.astype(str),
        rotation=45
    )

    # -------- cell annotations ------------

    for i in range(heatmap_table.shape[0]):
        for j in range(heatmap_table.shape[1]):

            value = heatmap_table.iloc[i, j]

            if pd.notna(value):

                color = "white" if value > 0.12 else "black"

                ax.text(
                    j,
                    i,
                    f"{value:.1%}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9
                )

    ax.set_xlabel("PD Bucket")
    ax.set_ylabel("LGD Bucket")
    ax.set_title(variables[variable]["title"])

    # Apply slide style
    from .utils import apply_slide_style
    apply_slide_style(ax)

    plt.tight_layout()

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig

# plot: loss distribution

def plot_loss_distribution(sim_losses, portfolio_amount, show_plot=True):

    sim_losses = np.asarray(sim_losses)

    # summary statistics
    mean_loss = sim_losses.mean()
    var95  = np.percentile(sim_losses, 95)
    var99  = np.percentile(sim_losses, 99)
    var999 = np.percentile(sim_losses, 99.9)

    fig, ax = plt.subplots(figsize=(12, 4))

    # histogram
    counts, bins, patches = ax.hist(
        sim_losses,
        bins=40,
        edgecolor="white",
        linewidth=0.7
    )

    # set x limit
    ax.set_xlim(sim_losses.min(), var999)

    light = "#d8d6ea"     # light purple
    dark  = "#4b0082"     # dark purple 

    # coloring
    for patch, left, right in zip(patches, bins[:-1], bins[1:]):
        midpoint = (left + right) / 2
        if midpoint <= var95:
            patch.set_facecolor(light)
        else:
            patch.set_facecolor(dark)
        patch.set_alpha(0.95)

    # vertical reference lines
    ax.axvline(mean_loss, color="gray"   , lw=1.5,          label="Mean")
    ax.axvline(var95    , color="#4b0082", lw=3  , ls="--", label="VaR 95%")
    ax.axvline(var99    , color="#4b0082", lw=2  , ls="-.", label="VaR 99%")
    ax.axvline(var999   , color="#4b0082", lw=2  , ls=":" , label="VaR 99.9%")

    # annotate vertical reference lines
    ymax = ax.get_ylim()[1]
    ax.text(mean_loss, ymax*0.98, "Mean"   , rotation=90, ha="right", va="top", fontsize=10, color="gray")
    ax.text(var95    , ymax*0.98, "VaR95"  , rotation=90, ha="right", va="top", fontsize=10, color="#4b0082")
    ax.text(var99    , ymax*0.98, "VaR99"  , rotation=90, ha="right", va="top", fontsize=10, color="#4b0082")
    ax.text(var999   , ymax*0.98, "VaR99.9", rotation=90, ha="right", va="top", fontsize=10, color="#4b0082")

    # shade the capital region
    ax.axvspan(var95, var999, color="#4b0082", alpha=0.08)

    # values x-axis
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{int(x):,}"))
    plt.xticks(rotation=35, ha="right")

    # remove axis
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_title("Monte-Carlo Portfolio Loss Distribution")
    ax.set_xlabel("Portfolio Loss (€)")
    ax.set_ylabel("Frequency")

    # grid
    ax.grid(True)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # summary box
    labels = (
        "Portfolio EAD\n"
        "Expected Loss\n"
        "VaR95\n"
        "VaR99\n"
        "VaR99.9\n"
        "Economic Capital"
    )

    values = (
        f"€{portfolio_amount/1e6:.1f}M\n"
        f"€{mean_loss/1e6:.2f}M\n"
        f"€{var95/1e6:.2f}M\n"
        f"€{var99/1e6:.2f}M\n"
        f"€{var999/1e6:.2f}M\n"        
        f"€{(var999-mean_loss)/1000:.0f}k"
    )

    ax.text(
        0.04, 0.90, labels,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
    )

    ax.text(
        0.28, 0.90, values,
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=10
    )

    # apply slide style 
    from .utils import apply_slide_style
    apply_slide_style(ax)

    plt.tight_layout()

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return fig

# report: plot distribution (PD, LGD, EAD)

def plot_distribution(df, variable):

    # -----------------------------
    # Settings
    # -----------------------------
    BASE_COLOR = "black"
    MEAN_COLOR = "purple"
    ALPHA_BASE = 0.95

    # -----------------------------
    # Bins & labels
    # -----------------------------
    if variable == "PD":

        bins = [
            0, 0.10, 0.20,
            0.30, 0.40, 0.50, 0.60,
            0.70, 0.80, 0.90, 1.00
        ]

        labels = [
            "0–10%", "10–20%",
            "20–30%", "30–40%", "40–50%", "50–60%",
            "60–70%", "70–80%", "80–90%", "90–100%"
        ]

        BASE_COLOR  = "#5B9BD5"

    elif variable == "LGD":

        bins = [
            0, 0.10, 0.20,
            0.30, 0.40, 0.50, 0.60,
            0.70, 0.80, 0.90, 1.00
        ]

        labels = [
            "0–10%", "10–20%",
            "20–30%", "30–40%", "40–50%", "50–60%",
            "60–70%", "70–80%", "80–90%", "90–100%"
        ]

        BASE_COLOR = "#2171B5"

    elif variable == "Amount":

        bins = [
            0, 1000, 2500, 5000,
            7500, 10000, 20000, np.inf
        ]

        labels = [
            "0–1k", "1–2.5k", "2.5–5k",
            "5–7.5k", "7.5–10k",
            "10–20k", ">20k"
        ]

    else:
        raise ValueError(
            "variable must be 'PD', 'LGD' or 'Amount'"
        )

    # -----------------------------
    # Aggregation
    # -----------------------------
    variable_bin = pd.cut(
        df[variable],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    table = (
        variable_bin
        .value_counts(sort=False)
        .rename("count")
        .to_frame()
    )

    table["share"] = (table["count"] / table["count"].sum())

    # -----------------------------
    # Figure
    # -----------------------------
    fig, ax = plt.subplots(figsize=(5, 4))

    x = np.arange(len(labels))

    ax.bar(
        x,
        table["share"],
        width=0.65,
        color=BASE_COLOR,
        alpha=ALPHA_BASE
    )

    # -----------------------------
    # Mean
    # -----------------------------
    mean_value = df[variable].mean()

    # -----------------------------
    # Ticks & labels
    # -----------------------------
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="center")

    ax.set_ylabel("Portfolio Share", size=24)
    ax.set_xlabel(variable, size=24)

    ax.yaxis.set_major_formatter(
        mtick.PercentFormatter(1, decimals=0)
    )

    # -----------------------------
    # Grid / appearance
    # -----------------------------
    ax.grid(axis="y", alpha=0.1)
    ax.grid(axis="x", visible=False)

    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0)

    ax.set_ylim(
        0,
        table["share"].max() * 1.25
    )

    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=22)

    # apply slide style 
    from .utils import apply_slide_style
    apply_slide_style(ax)

    plt.tight_layout()
    plt.close(fig)

    return fig

# plot number of loans and exposure grouped by variable

def plot_distribution_by_category(ds, category, exposure_column):

    # aggregate data

    agg_df = ds.groupby(category).agg(
        num_loans=(exposure_column, "count"),
        total_amount=(exposure_column, "sum")
    ).reset_index()

    # figure

    fig, ax1 = plt.subplots(figsize=(7, 6))

    # bar width

    x = np.arange(len(agg_df[category]))
    width = 0.4

    # plot number of loans

    ax1.bar(
        x - width/2,
        agg_df["num_loans"],
        width=width,
        color="black",
        label="Number of Loans"
    )

    ax1.set_ylabel("Number of Loans", color="black")
    ax1.tick_params(axis="y", labelcolor="black")

    ax1.set_xticks(x)
    ax1.set_xticklabels(
        agg_df[category],
        rotation=45,
        ha="right"
    )

    # plot total loan amount

    ax2 = ax1.twinx()

    ax2.bar(
        x + width/2,
        agg_df["total_amount"],
        width=width,
        color="red",
        label="Total Exposure Amount"
    )

    ax2.set_ylabel("Total Exposure Amount", color="red")
    ax2.tick_params(axis="y", labelcolor="red")

    # formating

    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, pos: f"{x:,.0f}"))
    ax2.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, pos: f"€{x / 1_000_000_000:.0f}b"))

    # title

    plt.title("Loans Distribution")

    # combined legend - top middle

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=1
    )

    plt.tight_layout()
    plt.show()

    return fig

# plot: PIE CHART

def plot_pie_chart(ds, variable):

    variable = variable
    var      = ds[variable].dropna()

    if   variable == "RemainingPaymentsRatio":

        title  = "Remaining Payments Ratio distribution"
        labels = ["Early life (>70%)", "Mid life (30–70%)", "Late life (<30%)"]

        hi = (var > 0.7).sum()                   # HIGH
        mi = ((var >= 0.3) & (var <= 0.7)).sum() # MID
        lo = (var < 0.3).sum()                   # LOW
        sizes  = [hi, mi, lo]
        colors = ["#8B5CF6", "#E879F9", "lightgray"]

    elif variable == "ExposureLoanToValue":

        title  = "Exposure LTV distribution"
        labels = ["High (>80%)", "Moderate (60–80%)", "Low (<60%)"]

        hi = (var > 0.8).sum()                   # HIGH / VERY HIGH
        mi = ((var >= 0.6) & (var <= 0.8)).sum() # MID
        lo = (var < 0.6).sum()                   # LOW
        sizes  = [hi, mi, lo]
        colors = ["#8B5CF6", "#E879F9", "lightgray"]

    else: 

        print("variable not implemented")

    # --------------------------------------------------
    # PIE CHART
    # --------------------------------------------------

    plt.figure(figsize=(3, 2))

    wedges, texts, autotexts = plt.pie(
        sizes,
        labels=labels,
        autopct=lambda p: f"{p:.1f}%" if p >= 3 else "",
        startangle=90,
        colors=colors
    )

    # Font sizes
    plt.setp(texts, fontsize=8)       # category labels
    plt.setp(autotexts, fontsize=8)   # percentages

    # --------------------------------------------------
    # TITLE / FORMATTING
    # --------------------------------------------------

    plt.title(title)
    plt.axis("equal")  # makes it a circle
    plt.show()

# plot drift

def plot_drift(drift_results, variable):

    data = drift_results[
        drift_results["Variable"] == variable
    ].copy()

    fig, ax = plt.subplots(figsize=(7, 2))

    ax.plot(
        data["Comparison"],
        data["PSI"],
        marker="o",
        color='black'
    )

    # Annotate the reference point
    reference = data.iloc[0]

    ax.annotate(
        "Reference",
        xy=(reference["Comparison"], reference["PSI"]),
        xytext=(4, 11),
        textcoords="offset points",
        ha="center",
        fontsize=8,
    )

    ax.set_title(f"Population Drift — {variable}")
    ax.set_xlabel("Period")
    ax.set_ylabel("PSI")

    # limit
    max_psi = max(data["PSI"])
    ax.set_ylim(0, max_psi * 1.1)

    # format
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    plt.tight_layout()

    return fig

# plot pareto

def plot_pareto(
    policy_grid,
    pareto_frontier,
    benchmark_policy=None,
    selected_policies=None
):

    fig, ax = plt.subplots(figsize=(5, 4))

    # benchmark policy
    if benchmark_policy is not None:
        pd_max, ead_max = benchmark_policy
        benchmark = policy_grid[(policy_grid["PD_max"] == pd_max) & (policy_grid["EAD_max"] == ead_max)]

    # exclude benchmark policy from all policies
    other_policies = policy_grid.drop(index=benchmark.index)

    # all policies: coloured by total exposure
    scatter = ax.scatter(
        other_policies["Approval_rate"] * 100,
        other_policies["Expected_Loss"] / 1_000_000,
        c=other_policies["Exposure"] / 1_000_000,
        cmap="viridis",
        s=12,
        alpha=0.45,
        edgecolors="none",
        label="All policies",
    )

    # colorbar: total exposure
    cbar = plt.colorbar(
        scatter,
        ax=ax,
        fraction=0.035,
        pad=0.04
    )
    cbar.set_label(
        "Total Exposure (M€)",
        fontsize=9,
        color="grey"
    )
    cbar.ax.tick_params(
        labelsize=8,
        colors="grey",
        length=2,
        width=0.6
    )

    # pareto
    ax.plot(
        pareto_frontier["Approval_rate"] * 100,
        pareto_frontier["Expected_Loss"] / 1_000_000,
        linewidth=2,
        linestyle="-",
        color="black",
        label="Pareto frontier",
        zorder=3,
    )

    # highlight benchmark policy
    if benchmark_policy is not None:
        ax.scatter(
            benchmark["Approval_rate"] * 100,
            benchmark["Expected_Loss"] / 1_000_000,
            marker="p",
            s=55,
            color="black",
            label="Base policy",
            zorder=5,
        )

    # highlight selected policies
    if selected_policies is not None:
        markers = ["D", "p", "^"]
        labels  = ["conservative", "balanced", "growth"]

        for i, (pd_max, ead_max) in enumerate(selected_policies):

            selected = pareto_frontier[
                (pareto_frontier["PD_max"] == pd_max)
                & (pareto_frontier["EAD_max"] == ead_max)
            ]

            if selected.empty:
                continue

            ax.scatter(
                selected["Approval_rate"] * 100,
                selected["Expected_Loss"] / 1_000_000,
                marker=markers[i % len(markers)],
                s=55,
                facecolors="white",
                edgecolors="black",
                linewidths=1.5,
                zorder=5,
                label=f"P{i+1}: {labels[i]}",
            )

    ax.set(
        xlabel="Approval Rate (%)",
        ylabel="Expected Loss (M€)",
        title="Credit Policy Optimisation",
    )

    ax.grid(alpha=0.3)
    ax.legend(
    fontsize=9,
    markerscale=0.85,
    handletextpad=0.6,
    labelspacing=0.4,
    frameon=True,
    framealpha=0.9,
    edgecolor="lightgrey")
    plt.tight_layout()
    plt.show()