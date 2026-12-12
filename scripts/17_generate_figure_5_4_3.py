from __future__ import annotations

import argparse
from typing import Iterable

import numpy as np
import pandas as pd
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

RUNNER_VERSION = "3.0-simplified-output"

GROUP_SPECS = [
    {
        "label": "Arab sector",
        "variables": ["sector_group", "sector", "sectr"],
        "values": ["Arab", "Arab sector", "1"],
    },
    {
        "label": "Gap-origin",
        "variables": ["is_gap", "gap_i", "gap_origin", "service_gap"],
        "values": ["1", "True", "Gap-origin"],
    },
    {
        "label": "Low income",
        "variables": ["is_low_income", "low_income", "income_group"],
        "values": ["1", "True", "Low income"],
    },
    {
        "label": "Older person",
        "variables": ["is_older", "older", "older_person", "age_65_plus"],
        "values": ["1", "True", "Older person"],
    },
    {
        "label": "Student",
        "variables": ["is_student", "student", "student_status"],
        "values": ["1", "True", "Student"],
    },
    {
        "label": "Secular sector",
        "variables": ["sector_group", "sector", "sectr"],
        "values": ["Secular", "Secular sector"],
    },
    {
        "label": "No car",
        "variables": ["is_no_car", "no_car", "car_ownership"],
        "values": ["1", "True", "No car"],
    },
    {
        "label": "Ultra-Orthodox sector",
        "variables": ["sector_group", "sector", "sectr"],
        "values": [
            "Ultra-Orthodox",
            "Ultra Orthodox",
            "Ultra-Orthodox sector",
            "Haredi",
        ],
    },
]


COLUMN_ALIASES = {
    "group_variable": [
        "group_variable",
        "group_attribute",
        "attribute",
        "group_name",
    ],
    "group_value": [
        "group_value",
        "value",
        "group",
        "group_label",
    ],
    "n_requests": [
        "n_requests",
        "requests",
        "group_requests",
        "n",
        "count",
    ],
    "drt_rate": [
        "drt_expected_access_rate",
        "drt_access_rate",
        "drt_within_threshold_rate",
        "drt_within_15_rate",
        "drt_rate",
    ],
    "walking_rate": [
        "walking_access_rate",
        "walk_access_rate",
        "walking_within_threshold_rate",
        "walking_within_15_rate",
        "walking_rate",
    ],
    "transit_rate": [
        "transit_access_rate",
        "public_transit_access_rate",
        "gtfs_access_rate",
        "transit_within_threshold_rate",
        "transit_within_15_rate",
        "transit_rate",
    ],
}



# Publication typography: sizes refer to the final manuscript width in inches.
# Set this to the actual inserted width; use 3.4 for an individual half-page panel.
PUBLICATION_WIDTH_IN = 7.0

def _publication_typography(fig):
    """Normalize text at export, including legends and colorbar tick labels."""
    from matplotlib.text import Text
    import textwrap
    scale = fig.get_figwidth() / PUBLICATION_WIDTH_IN
    for item in fig.findobj(match=Text):
        if item.get_text().strip():
            item.set_fontfamily("DejaVu Sans")
            item.set_fontsize(9.0 * scale)
    for ax in fig.axes:
        for label in (ax.xaxis.label, ax.yaxis.label):
            label.set_fontsize(10.0 * scale)
        for title in (ax.title, ax._left_title, ax._right_title):
            title.set_fontsize(11.0 * scale)
            title.set_fontweight("semibold")
            if title.get_text():
                width = max(24, int(PUBLICATION_WIDTH_IN * ax.get_position().width * 11))
                title.set_text("\n".join(textwrap.fill(line, width=width,
                    break_long_words=False, break_on_hyphens=False)
                    for line in title.get_text().splitlines()))
    if fig._suptitle is not None:
        fig._suptitle.set_fontsize(12.0 * scale)
    # Keep vector-export text editable and raster exports sharp.
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "savefig.dpi": 600})

def canonical(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    if text in {"1.0", "true", "yes", "y"}:
        text = "1"
    return "".join(character for character in text if character.isalnum())


def first_existing(
    columns: Iterable[object],
    aliases: Iterable[str],
) -> str | None:
    original = {str(column): str(column) for column in columns}
    lowered = {str(column).lower(): str(column) for column in columns}

    for alias in aliases:
        if alias in original:
            return original[alias]
        if alias.lower() in lowered:
            return lowered[alias.lower()]
    return None


def load_group_results(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame.loc[
        :,
        ~frame.columns.astype(str).str.startswith("Unnamed"),
    ].copy()

    rename: dict[str, str] = {}
    for target, aliases in COLUMN_ALIASES.items():
        found = first_existing(frame.columns, aliases)
        if found is not None:
            rename[found] = target

    frame = frame.rename(columns=rename)

    required = {
        "group_variable",
        "group_value",
        "drt_rate",
        "walking_rate",
        "transit_rate",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise KeyError(
            f"Missing required columns in {path}: {missing}\n"
            f"Available columns: {list(frame.columns)}"
        )

    for column in [
        "drt_rate",
        "walking_rate",
        "transit_rate",
    ]:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    if "n_requests" in frame.columns:
        frame["n_requests"] = pd.to_numeric(
            frame["n_requests"],
            errors="coerce",
        )
    else:
        frame["n_requests"] = np.nan

    frame["_variable_key"] = frame["group_variable"].map(canonical)
    frame["_value_key"] = frame["group_value"].map(canonical)

    return frame



def summarize_requests(path: Path) -> pd.DataFrame:
    """Average request probabilities within scenarios, then weight scenarios equally."""
    data = pd.read_csv(path)
    required = {"scenario_id", "request_id", "drt_access_probability",
                "walk_within_threshold", "transit_within_threshold"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing request columns: {sorted(missing)}")
    if data[["scenario_id", "request_id"]].isna().any().any():
        raise ValueError("Scenario and request identifiers must be present.")
    if data.duplicated(["scenario_id", "request_id"]).any():
        raise ValueError("Expected one consensus row per scenario and request.")
    for column in ["walk_within_threshold", "transit_within_threshold"]:
        normalized = data[column].astype(str).str.strip().str.lower()
        mapping = {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0,
                   "1.0": 1.0, "0.0": 0.0}
        data[column] = normalized.map(mapping)
    data["drt_access_probability"] = pd.to_numeric(
        data["drt_access_probability"], errors="coerce")
    rate_columns = ["drt_access_probability", "walk_within_threshold",
                    "transit_within_threshold"]
    if data[rate_columns].isna().any().any():
        raise ValueError("Missing or invalid accessibility values.")
    if not data[rate_columns].apply(lambda x: x.between(0, 1).all()).all():
        raise ValueError("Accessibility values must be between zero and one.")
    rows = []
    attributes = ["is_gap", "is_low_income", "is_no_car", "is_older",
                  "is_80plus", "is_disabled", "is_student", "sector_group",
                  "gender_group", "age_group"]
    for attribute in attributes:
        if attribute not in data:
            continue
        for value, group in data.dropna(subset=[attribute]).groupby(attribute):
            scenario_rates = group.groupby("scenario_id")[rate_columns].mean()
            rates = scenario_rates.mean()
            rows.append({
                "group_variable": attribute, "group_value": value,
                "n_requests": len(group), "n_scenarios": len(scenario_rates),
                "drt_expected_access_rate": rates["drt_access_probability"],
                "walking_access_rate": rates["walk_within_threshold"],
                "transit_access_rate": rates["transit_within_threshold"],
                "aggregation_method": "equal_scenario_mean",
            })
    return pd.DataFrame(rows)


def find_group_row(
    frame: pd.DataFrame,
    spec: dict[str, object],
) -> pd.Series:
    variable_keys = {
        canonical(value)
        for value in spec["variables"]
    }
    value_keys = {
        canonical(value)
        for value in spec["values"]
    }

    subset = frame.loc[
        frame["_variable_key"].isin(variable_keys)
        & frame["_value_key"].isin(value_keys)
    ]

    if subset.empty:
        available = (
            frame[["group_variable", "group_value"]]
            .drop_duplicates()
            .sort_values(["group_variable", "group_value"])
            .to_dict("records")
        )
        raise ValueError(
            f"Could not find the requested group: {spec['label']}.\n"
            f"Available group definitions: {available}"
        )

    if len(subset) > 1:
        # Prefer the row with the largest reported request count when duplicate
        # summaries exist.
        subset = subset.sort_values(
            "n_requests",
            ascending=False,
            na_position="last",
        )

    return subset.iloc[0]


def build_group_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for spec in GROUP_SPECS:
        row = find_group_row(frame, spec)

        drt = float(row["drt_rate"])
        walking = float(row["walking_rate"])
        transit = float(row["transit_rate"])

        requests = row.get("n_requests", np.nan)
        requests_value = (
            int(round(float(requests)))
            if pd.notna(requests)
            else pd.NA
        )

        rows.append(
            {
                "Group": spec["label"],
                "Requests": requests_value,
                "Valid scenarios": int(row["n_scenarios"]),
                "DRT within-15-minute rate": drt,
                "Walking within-15-minute rate": walking,
                "GTFS transit within-15-minute rate": transit,
                "DRT - walking (pp)": 100.0 * (drt - walking),
                "DRT - transit (pp)": 100.0 * (drt - transit),
            }
        )

    return pd.DataFrame(rows)


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Figure 5.4.3: group-level multimodal accessibility."
        )
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Optional group summary, marked aggregation_method=equal_scenario_mean.",
    )
    parser.add_argument(
        "--request-input",
        default="outputs/metrics/multimodal_evaluation/request_consensus_across_seeds.csv",
        help="Request probabilities averaged across the same solver seeds for every request.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/paper_results/chapter5_multimodal",
    )
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument(
        "--show-values",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def plot_figure(
    table: pd.DataFrame,
    output: Path,
    dpi: int,
    show_values: bool,
) -> None:
    groups = table["Group"].tolist()
    y = np.arange(len(groups), dtype=float)

    modes = [
        (
            "Walking",
            "Walking within-15-minute rate",
            "o",
            0.18,
        ),
        (
            "GTFS public transit",
            "GTFS transit within-15-minute rate",
            "s",
            0.00,
        ),
        (
            "Proposed DRT",
            "DRT within-15-minute rate",
            "D",
            -0.18,
        ),
    ]

    default_colors = (
        plt.rcParams["axes.prop_cycle"]
        .by_key()["color"]
    )

    fig, ax = plt.subplots(figsize=(10.5, 6.6))

    # A light range line emphasizes the gap between the lowest and highest
    # mode for each audited group.
    for row_index, (_, row) in enumerate(table.iterrows()):
        values = [
            float(row["Walking within-15-minute rate"]),
            float(row["GTFS transit within-15-minute rate"]),
            float(row["DRT within-15-minute rate"]),
        ]
        ax.plot(
            [min(values), max(values)],
            [y[row_index], y[row_index]],
            linewidth=2.5,
            alpha=0.16,
            solid_capstyle="round",
            zorder=1,
        )

    for mode_index, (
        label,
        column,
        marker,
        vertical_offset,
    ) in enumerate(modes):
        values = table[column].to_numpy(dtype=float)
        mode_y = y + vertical_offset

        ax.scatter(
            values,
            mode_y,
            s=58,
            marker=marker,
            label=label,
            color=default_colors[
                mode_index % len(default_colors)
            ],
            zorder=3,
        )

        if show_values:
            for value, y_value in zip(values, mode_y):
                # Keep the text readable near the right edge.
                if value >= 0.965:
                    horizontal_alignment = "right"
                    x_offset = -7
                else:
                    horizontal_alignment = "left"
                    x_offset = 7

                ax.annotate(
                    f"{value:.1%}",
                    (value, y_value),
                    xytext=(x_offset, 0),
                    textcoords="offset points",
                    va="center",
                    ha=horizontal_alignment,
                    fontsize=8.0,
                )

    ax.set_yticks(y)
    ax.set_yticklabels(groups)
    ax.invert_yaxis()

    all_rates = table[
        [
            "DRT within-15-minute rate",
            "Walking within-15-minute rate",
            "GTFS transit within-15-minute rate",
        ]
    ].to_numpy(dtype=float)

    lower = max(
        0.0,
        float(np.nanmin(all_rates)) - 0.06,
    )
    upper = min(
        1.04,
        max(1.0, float(np.nanmax(all_rates)) + 0.04),
    )

    ax.set_xlim(lower, upper)
    ax.set_xlabel("Within-15-minute accessibility rate")
    ax.set_ylabel("Equity-audit group")
    ax.set_title(
        (
            "Group-level multimodal accessibility under DRT, "
            "walking, and GTFS transit"
        ),
        loc="left",
        pad=14,
    )

    ax.grid(
        True,
        axis="x",
        alpha=0.25,
    )
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=3,
        frameon=True,
    )

    # The explanatory note is provided in the paper caption rather than
    # inside the figure.
    _publication_typography(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _publication_typography(fig)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    _publication_typography(fig)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    _publication_typography(fig)
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.input:
        summary = pd.read_csv(args.input)
        if "aggregation_method" not in summary or not summary["aggregation_method"].eq("equal_scenario_mean").all():
            raise ValueError("Use a scenario-averaged group CSV or provide --request-input.")
        summary_path = Path(args.input)
    else:
        summary = summarize_requests(Path(args.request_input))
        summary_path = output_dir / "group_drt_vs_benchmarks_scenario_mean.csv"
        summary.to_csv(summary_path, index=False)
    table = build_group_table(load_group_results(summary_path))

    plot_data_path = (
        output_dir
        / "Figure_5_4_3_group_multimodal_plot_data.csv"
    )
    output = (
        output_dir
        / "Figure_5_4_3_group_multimodal_accessibility.png"
    )

    table.to_csv(plot_data_path, index=False)
    plot_figure(
        table,
        output,
        args.dpi,
        args.show_values,
    )

    print(table.to_string(index=False))
    print(f"Saved: {plot_data_path}")
    print(f"Saved: {output}")
    print(f"Saved: {output.with_suffix('.pdf')}")
    print(f"Saved: {output.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
