import pandas as pd
import numpy as np
from IPython.display import display, HTML

# utility: clean table format

def clean_table_format(df, decimals=3):
    df = df.copy()

    def fmt(x):

        # Interval objects
        if isinstance(x, pd.Interval):

            left = x.left
            right = x.right

            # Replace tiny negative lower bound with 0
            if np.isclose(left, 0, atol=10**(-decimals)):
                left = 0

            left = f"{left:.{decimals}f}".rstrip("0").rstrip(".")
            right = f"{right:.{decimals}f}".rstrip("0").rstrip(".")

            return f"({left}, {right}]"

        # Numeric values
        if isinstance(x, (int, float, np.integer, np.floating)):
            # Display whole numbers as integers
            if float(x).is_integer():
                return str(int(x))

            # Otherwise remove trailing zeros
            return f"{float(x):.{decimals}f}"#.rstrip("0").rstrip(".")

        return x

    return df.map(fmt)

# utility: display table

def display_table(df, decimals=3, hide_index=True):
    df = clean_table_format(df, decimals)

    styler = df.style

    if hide_index:
        styler = styler.hide(axis="index")

    display(styler)

# utility: format policy table

def format_policy_table(df):

    formatted = df.copy()

    # Remove rows where all values are NaN
    formatted = formatted.dropna(how="all")

    # 3 decimal places
    for metric in ["AUC", "KS", "Brier"]:

        if metric in formatted.index:

            formatted.loc[metric] = formatted.loc[metric].map(
                lambda x: f"{x:.3f}" if pd.notna(x) else ""
            )

    # Percentages
    for metric in ["Observed_DR", "Mean_PD", "EL_Rate"]:

        if metric in formatted.index:

            formatted.loc[metric] = formatted.loc[metric].map(
                lambda x: f"{x:.2%}" if pd.notna(x) else ""
            )

    # Whole numbers with thousands separator
    for metric in [
        "Exposure",
        "EL_Total",
        "Expected Loss (Monte-Carlo)",
        "Economic Capital (Monte-Carlo)"
    ]:

        if metric in formatted.index:

            formatted.loc[metric] = formatted.loc[metric].map(
                lambda x: f"{x:,.0f}" if pd.notna(x) else ""
            )

    # Left-align the index
    formatted.index.name = None

    return formatted

# utility: apply common plot style 

def apply_slide_style(ax, ax_top=None):

    ax.tick_params(axis="both", labelsize=11)
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.title.set_size(14)
    ax.title.set_weight("bold")

    if ax_top is not None:
        ax_top.tick_params(axis="x", labelsize=11)
        ax_top.xaxis.label.set_size(12)

# utility: log experiment to W&B

def log_to_wandb(
    metrics,
    calibration,
    window,
    cal_plot,
    dataset="OOT"
):
    import wandb

    wandb.login()

    wandb.init(
        project="my-credit-risk-model",
        name="CALIBRATION WINDOW",
        config={
            "dataset": dataset,
            "calibration": calibration,
            "window": window
        }
    )

    wandb.log(metrics)
    wandb.log({
        "Calibration Plot": wandb.Image(cal_plot)
    })

    wandb.finish()

# utility: preview pdf in notebook

def preview_pdf(pdf_path):

    import pymupdf
    from IPython.display import display
    from PIL import Image
    import io

    pdf_path = pdf_path
    pdf = pymupdf.open(str(pdf_path))

    for page in pdf:
        pix = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5))
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        display(img)

# utility: display card

def show_card(full_approval_rate=None, 
              part_approval_rate=None, 
              rejection_rate=None, 
              expected_loss=None, 
              economic_capital=None):

    html = f"""
    <div style="
    background: linear-gradient(135deg, #4b0082, #d8d6ea);
    color: white;
    padding: 25px;
    border-radius: 16px;
    width: 350px;
    font-family: Arial;
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    ">

    <p style="font-size: 13px; opacity: 0.8; margin-top: 0;">
        CREDIT DECISIONING
    </p>

    <div style="
        display: flex;
        justify-content: space-between;
        text-align: center;
        gap: 8px;
        margin: 25px 0;
    ">

        <div style="flex: 1;">
            <h1 style="font-size: 30px; margin: 0;">
                {full_approval_rate:.1%}
            </h1>
            <p style="font-size: 12px; opacity: 0.85;">
                Full Approval
            </p>
        </div>

        <div style="flex: 1;">
            <h1 style="font-size: 30px; margin: 0;">
                {part_approval_rate:.1%}
            </h1>
            <p style="font-size: 12px; opacity: 0.85;">
                Partial Approval
            </p>
        </div>

        <div style="flex: 1;">
            <h1 style="font-size: 30px; margin: 0;">
                {rejection_rate:.1%}
            </h1>
            <p style="font-size: 12px; opacity: 0.85;">
                Rejection
            </p>
        </div>

    </div>

    <hr style="border-color: rgba(255,255,255,0.5);">

    <p>Expected Loss: <b>€{expected_loss:,.0f}</b></p>
    <p>Economic Capital: <b>€{economic_capital:,.0f}</b></p>

    </div>
    """

    display(HTML(html))