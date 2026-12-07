import argparse
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import plotly.graph_objects as go
from plotly.graph_objs._figure import Figure
from plotly.subplots import make_subplots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Plotly train/validation loss comparison plots across ablation dimensions."
    )
    parser.add_argument(
        "--loss-base-dir",
        type=str,
        default="../loss_values",
        help="Base directory containing loss subfolders (default: ../loss_values).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="../output/loss_comparisons",
        help="Directory to save HTML and/or SVG plots (default: ../output/loss_comparisons).",
    )
    parser.add_argument(
        "--save-html",
        action="store_true",
        help="Save interactive HTML files for each generated figure.",
    )
    parser.add_argument(
        "--save-svg",
        action="store_true",
        help="Save SVG files for each generated figure (requires kaleido).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not call figure.show() in interactive/browser environments.",
    )
    return parser.parse_args()


def load_loss_values(
    folder_name: str,
    is_train: bool,
    loss_base_dir: str | Path = "../loss_values",
) -> List[float]:
    file_prefix = "train" if is_train else "val"
    file_path = Path(loss_base_dir) / folder_name / f"{file_prefix}_losses.pkl"
    with open(file_path, "rb") as f:
        loss_values = pickle.load(f)
    return list(loss_values)


def safe_load_loss_values(
    folder_name: str,
    is_train: bool,
    loss_base_dir: str | Path = "../loss_values",
) -> Optional[List[float]]:
    try:
        values = load_loss_values(folder_name, is_train, loss_base_dir=loss_base_dir)
        if not values:
            print(f"[Warning] Empty loss list in {folder_name} ({'train' if is_train else 'val'}).")
            return None
        return values
    except FileNotFoundError:
        print(
            f"[Warning] Missing loss file for '{folder_name}' "
            f"({'train_losses.pkl' if is_train else 'val_losses.pkl'}). Skipping series."
        )
        return None


def plot_losses(
    line_configs: List[dict],
    iterations: np.ndarray,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    width: int = 1200,
    height: int = 700,
    yaxis_range: Optional[List[float]] = None,
    save_figure: bool = False,
    save_path: str | Path = "plot.svg",
    legend_y_anchor: str = "top",
    legend_y: float = 1,
    legend_x_anchor: str = "right",
    legend_x: float = 1,
) -> Figure:
    figure = make_subplots(specs=[[{"secondary_y": True}]])

    for config in line_configs:
        y_data = config["data"]
        x_data = iterations[: len(y_data)] if len(y_data) != len(iterations) else iterations
        figure.add_trace(
            go.Scatter(
                x=x_data,
                y=y_data,
                mode="lines+markers",
                name=config["name"],
                hovertemplate="<b>Iteration</b>: %{x}<br><b>Loss</b>: %{y:.4f}<br>",
                line=dict(
                    color=config["color"],
                    width=config["width"],
                    dash=config["dash"],
                ),
                marker=dict(
                    symbol=config["marker_symbol"],
                    size=8,
                    color=config["color"],
                    line=dict(width=1, color="black"),
                ),
            ),
            secondary_y=False,
        )

    max_len = max([len(c["data"]) for c in line_configs] + [len(iterations), 1])

    figure.update_layout(
        font=dict(family="Arial", size=14, color="black"),
        title={
            "text": title,
            "y": 0.95,
            "x": 0.5,
            "xanchor": "center",
            "yanchor": "top",
            "font": dict(size=18),
        },
        autosize=False,
        width=width,
        height=height,
        margin=dict(l=80, r=50, b=150, t=100, pad=10),
        showlegend=True,
        xaxis=dict(
            title=xaxis_title,
            showgrid=True,
            gridcolor="lightgrey",
            tickmode="linear",
            tick0=0,
            dtick=max(1, max_len // 10),
        ),
        yaxis=dict(
            title=yaxis_title,
            showgrid=True,
            gridcolor="lightgrey",
            zeroline=True,
            zerolinecolor="black",
            zerolinewidth=1,
            range=yaxis_range,
        ),
        legend=dict(
            yanchor=legend_y_anchor,
            y=legend_y,
            xanchor=legend_x_anchor,
            x=legend_x,
            bgcolor="rgba(255, 255, 255, 0.7)",
            bordercolor="lightgrey",
            borderwidth=1,
        ),
        plot_bgcolor="white",
    )

    if save_figure:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        figure.write_image(str(out), format=out.suffix.lstrip(".") or "svg")

    return figure


def build_line_configs(
    series_specs: List[tuple],
    data_map: Dict[str, Dict[str, Optional[List[float]]]],
    split_key: str,
) -> List[dict]:
    configs: List[dict] = []
    for key, display_name, color, marker_symbol in series_specs:
        series_data = data_map.get(key, {}).get(split_key)
        if series_data is not None:
            configs.append(
                {
                    "name": display_name,
                    "data": series_data,
                    "color": color,
                    "dash": "solid",
                    "width": 2,
                    "marker_symbol": marker_symbol,
                }
            )
    return configs


def infer_iterations(line_configs: List[dict], fallback_key: Optional[str], data_map: Dict, split_key: str) -> np.ndarray:
    if fallback_key and data_map.get(fallback_key, {}).get(split_key):
        return np.arange(1, len(data_map[fallback_key][split_key]) + 1)
    if line_configs:
        max_len = max(len(c["data"]) for c in line_configs)
        return np.arange(1, max_len + 1)
    return np.arange(1, 2)


def export_figure(
    fig: Figure,
    slug: str,
    output_dir: Path,
    save_html: bool,
    save_svg: bool,
    no_show: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_html:
        html_file = output_dir / f"{slug}.html"
        fig.write_html(str(html_file))
        print(f"Saved HTML: {html_file}")
    if save_svg:
        svg_file = output_dir / f"{slug}.svg"
        fig.write_image(str(svg_file), format="svg")
        print(f"Saved SVG: {svg_file}")
    if not no_show and (os.environ.get("DISPLAY") or "ipykernel" in sys.modules):
        fig.show()


def run_comparisons(args: argparse.Namespace) -> None:
    base_dir = args.loss_base_dir
    out_dir = Path(args.output_dir)

    # 1. Positional encoding
    pe_folders = {
        "absolute": "absolute_positional_encoding",
        "relative": "relative_positional_encoding",
        "sinusoidal": "sinusoidal_positional_encoding",
        "none": "no_positional_encoding",
        "rope": "rope",
    }
    positional_encodings = {
        k: {
            "train": safe_load_loss_values(v, True, base_dir),
            "val": safe_load_loss_values(v, False, base_dir),
        }
        for k, v in pe_folders.items()
    }
    pe_specs = [
        ("absolute", "Absolute positional encoding", "#1f77b4", 0),
        ("sinusoidal", "Sinusoidal positional encoding", "#ff7f0e", 1),
        ("relative", "Relative positional encoding", "#2ca02c", 2),
        ("none", "No positional encoding", "#d62728", 3),
        ("rope", "Rotary positional encoding (RoPE)", "#9467bd", 4),
    ]
    pe_train_cfg = build_line_configs(pe_specs, positional_encodings, "train")
    if pe_train_cfg:
        fig = plot_losses(
            line_configs=pe_train_cfg,
            iterations=infer_iterations(pe_train_cfg, "none", positional_encodings, "train"),
            title="Training losses for different positional encodings",
            xaxis_title="Iterations",
            yaxis_title="Training loss",
            yaxis_range=[4.5, 7],
        )
        export_figure(fig, "01_positional_encoding_train", out_dir, args.save_html, args.save_svg, args.no_show)

    pe_val_cfg = build_line_configs(pe_specs, positional_encodings, "val")
    if pe_val_cfg:
        fig = plot_losses(
            line_configs=pe_val_cfg,
            iterations=infer_iterations(pe_val_cfg, "none", positional_encodings, "val"),
            title="Validation losses for different positional encodings",
            xaxis_title="Iterations",
            yaxis_title="Validation loss",
            yaxis_range=[4, 6],
        )
        export_figure(fig, "01_positional_encoding_val", out_dir, args.save_html, args.save_svg, args.no_show)

    # 2. Attention mechanisms
    attn_folders = {
        "local": "local_attention",
        "multi_query": "multi_query_attention",
        "grouped": "grouped_query_attention",
        "linear": "linear_attention",
        "big_bird": "big_bird",
        "latent": "multi_head_latent_attention",
    }
    attention_mechanisms = {
        k: {
            "train": safe_load_loss_values(v, True, base_dir),
            "val": safe_load_loss_values(v, False, base_dir),
        }
        for k, v in attn_folders.items()
    }
    attn_specs = [
        ("local", "Local attention", "#1f77b4", 0),
        ("multi_query", "Multi Query attention", "#ff7f0e", 1),
        ("grouped", "Grouped query attention", "#2ca02c", 2),
        ("linear", "Linear attention", "#d62728", 3),
        ("big_bird", "Sparse attention (Big Bird)", "#9467bd", 4),
        ("latent", "Multi-head latent attention", "#8c564b", 5),
    ]
    attn_train_cfg = build_line_configs(attn_specs, attention_mechanisms, "train")
    if attn_train_cfg:
        fig = plot_losses(
            line_configs=attn_train_cfg,
            iterations=infer_iterations(attn_train_cfg, "local", attention_mechanisms, "train"),
            title="Training losses for different attention mechanisms",
            xaxis_title="Iterations",
            yaxis_title="Training loss",
        )
        export_figure(fig, "02_attention_mechanisms_train", out_dir, args.save_html, args.save_svg, args.no_show)

    attn_val_cfg = build_line_configs(attn_specs, attention_mechanisms, "val")
    if attn_val_cfg:
        fig = plot_losses(
            line_configs=attn_val_cfg,
            iterations=infer_iterations(attn_val_cfg, "local", attention_mechanisms, "val"),
            title="Validation losses for different attention mechanisms",
            xaxis_title="Iterations",
            yaxis_title="Validation loss",
        )
        export_figure(fig, "02_attention_mechanisms_val", out_dir, args.save_html, args.save_svg, args.no_show)

    # 3. Activation functions
    act_folders = {
        "gelu": "multi_head_latent_attention_gelu",
        "swiglu": "multi_head_latent_attention_swiglu",
        "relu": "multi_head_latent_attention",
    }
    activation_functions = {
        k: {
            "train": safe_load_loss_values(v, True, base_dir),
            "val": safe_load_loss_values(v, False, base_dir),
        }
        for k, v in act_folders.items()
    }
    act_specs = [
        ("relu", "ReLU", "#1f77b4", 0),
        ("gelu", "GeLU", "#ff7f0e", 1),
        ("swiglu", "SwiGLU", "#2ca02c", 2),
    ]
    act_train_cfg = build_line_configs(act_specs, activation_functions, "train")
    if act_train_cfg:
        fig = plot_losses(
            line_configs=act_train_cfg,
            iterations=infer_iterations(act_train_cfg, "relu", activation_functions, "train"),
            title="Training losses for different activation functions",
            xaxis_title="Iterations",
            yaxis_title="Training loss",
            yaxis_range=[4.8, 5.5],
        )
        export_figure(fig, "03_activation_functions_train", out_dir, args.save_html, args.save_svg, args.no_show)

    act_val_cfg = build_line_configs(act_specs, activation_functions, "val")
    if act_val_cfg:
        fig = plot_losses(
            line_configs=act_val_cfg,
            iterations=infer_iterations(act_val_cfg, "relu", activation_functions, "val"),
            title="Validation losses for different activation functions",
            xaxis_title="Iterations",
            yaxis_title="Validation loss",
            yaxis_range=[4.5, 5],
        )
        export_figure(fig, "03_activation_functions_val", out_dir, args.save_html, args.save_svg, args.no_show)

    # 4. Normalization methods
    norm_folders = {
        "rms_norm": "multi_head_latent_attention_swiglu_rms_norm",
        "layer_norm": "multi_head_latent_attention_swiglu",
    }
    normalization_methods = {
        k: {
            "train": safe_load_loss_values(v, True, base_dir),
            "val": safe_load_loss_values(v, False, base_dir),
        }
        for k, v in norm_folders.items()
    }
    norm_specs = [
        ("rms_norm", "RMSNorm", "#1f77b4", 0),
        ("layer_norm", "LayerNorm", "#ff7f0e", 1),
    ]
    norm_train_cfg = build_line_configs(norm_specs, normalization_methods, "train")
    if norm_train_cfg:
        fig = plot_losses(
            line_configs=norm_train_cfg,
            iterations=infer_iterations(norm_train_cfg, "rms_norm", normalization_methods, "train"),
            title="Training losses for different normalization methods",
            xaxis_title="Iterations",
            yaxis_title="Training loss",
            yaxis_range=[4.9, 5.5],
        )
        export_figure(fig, "04_normalization_methods_train", out_dir, args.save_html, args.save_svg, args.no_show)

    norm_val_cfg = build_line_configs(norm_specs, normalization_methods, "val")
    if norm_val_cfg:
        fig = plot_losses(
            line_configs=norm_val_cfg,
            iterations=infer_iterations(norm_val_cfg, "rms_norm", normalization_methods, "val"),
            title="Validation losses for different normalization methods",
            xaxis_title="Iterations",
            yaxis_title="Validation loss",
            yaxis_range=[4.5, 4.8],
        )
        export_figure(fig, "04_normalization_methods_val", out_dir, args.save_html, args.save_svg, args.no_show)

    # 5. Normalization placement
    place_folders = {
        "post_layer_norm": "multi_head_latent_attention_swiglu_post_normalization",
        "pre_layer_norm": "multi_head_latent_attention_swiglu",
    }
    normalization_placement = {
        k: {
            "train": safe_load_loss_values(v, True, base_dir),
            "val": safe_load_loss_values(v, False, base_dir),
        }
        for k, v in place_folders.items()
    }
    place_specs = [
        ("post_layer_norm", "Post LayerNorm", "#1f77b4", 0),
        ("pre_layer_norm", "Pre LayerNorm", "#ff7f0e", 1),
    ]
    place_train_cfg = build_line_configs(place_specs, normalization_placement, "train")
    if place_train_cfg:
        fig = plot_losses(
            line_configs=place_train_cfg,
            iterations=infer_iterations(place_train_cfg, "post_layer_norm", normalization_placement, "train"),
            title="Training losses for different normalization placements",
            xaxis_title="Iterations",
            yaxis_title="Training loss",
            yaxis_range=[4.7, 5.3],
        )
        export_figure(fig, "05_normalization_placement_train", out_dir, args.save_html, args.save_svg, args.no_show)

    place_val_cfg = build_line_configs(place_specs, normalization_placement, "val")
    if place_val_cfg:
        fig = plot_losses(
            line_configs=place_val_cfg,
            iterations=infer_iterations(place_val_cfg, "post_layer_norm", normalization_placement, "val"),
            title="Validation losses for different normalization placements",
            xaxis_title="Iterations",
            yaxis_title="Validation loss",
            yaxis_range=[4.5, 5],
        )
        export_figure(fig, "05_normalization_placement_val", out_dir, args.save_html, args.save_svg, args.no_show)

    # 6. Dropout or not
    drop_folders = {
        "no_dropout": "multi_head_latent_attention_swiglu_post_normalization_no_dropout",
        "dropout": "multi_head_latent_attention_swiglu",
    }
    dropout_or_not = {
        k: {
            "train": safe_load_loss_values(v, True, base_dir),
            "val": safe_load_loss_values(v, False, base_dir),
        }
        for k, v in drop_folders.items()
    }
    drop_specs = [
        ("no_dropout", "No dropout", "#1f77b4", 0),
        ("dropout", "Dropout", "#ff7f0e", 1),
    ]
    drop_train_cfg = build_line_configs(drop_specs, dropout_or_not, "train")
    if drop_train_cfg:
        fig = plot_losses(
            line_configs=drop_train_cfg,
            iterations=infer_iterations(drop_train_cfg, "dropout", dropout_or_not, "train"),
            title="Training losses for different dropout settings",
            xaxis_title="Iterations",
            yaxis_title="Training loss",
            yaxis_range=[4.7, 5.3],
        )
        export_figure(fig, "06_dropout_comparison_train", out_dir, args.save_html, args.save_svg, args.no_show)

    drop_val_cfg = build_line_configs(drop_specs, dropout_or_not, "val")
    if drop_val_cfg:
        fig = plot_losses(
            line_configs=drop_val_cfg,
            iterations=infer_iterations(drop_val_cfg, "dropout", dropout_or_not, "val"),
            title="Validation losses for different dropout settings",
            xaxis_title="Iterations",
            yaxis_title="Validation loss",
            yaxis_range=[4.3, 5],
        )
        export_figure(fig, "06_dropout_comparison_val", out_dir, args.save_html, args.save_svg, args.no_show)

    # 7. Putting everything together (Architecture Evolution Phases 0-4)
    evo_folders = {
        "phase_0": "multi_head_latent_attention",
        "phase_1": "final_model_phase_1",
        "phase_2": "final_model_phase_2",
        "phase_3": "final_model_phase_3",
        "phase_4": "final_model_phase_4",
    }
    architecture_evolution = {
        k: {
            "train": safe_load_loss_values(v, True, base_dir),
            "val": safe_load_loss_values(v, False, base_dir),
        }
        for k, v in evo_folders.items()
    }
    evo_specs = [
        ("phase_0", "Phase 0: Positional Encoding + MLA + ReLU + Pre-Norm + LayerNorm", "#1f77b4", 0),
        ("phase_1", "Phase 1: RoPE + MLA + ReLU + Pre-Norm + LayerNorm", "#ff7f0e", 1),
        ("phase_2", "Phase 2: RoPE + MLA + ReLU + Post-Norm + LayerNorm", "#009E73", 2),
        ("phase_3", "Phase 3: RoPE + MLA + Swiglu + Post-Norm + LayerNorm", "#D55E00", 3),
        ("phase_4", "Phase 4: RoPE + MLA + Swiglu + Post-Norm + LayerNorm + No Dropout", "#CC79A7", 4),
    ]
    evo_train_cfg = build_line_configs(evo_specs, architecture_evolution, "train")
    if evo_train_cfg:
        fig = plot_losses(
            line_configs=evo_train_cfg,
            iterations=infer_iterations(evo_train_cfg, "phase_1", architecture_evolution, "train"),
            title="Training losses for different architecture phases",
            xaxis_title="Iterations",
            yaxis_title="Training loss",
            yaxis_range=[4.5, 5.3],
            legend_y_anchor="bottom",
            legend_y=0.025,
            legend_x_anchor="left",
            legend_x=0.025,
        )
        export_figure(fig, "07_architecture_evolution_train", out_dir, args.save_html, args.save_svg, args.no_show)

    evo_val_cfg = build_line_configs(evo_specs, architecture_evolution, "val")
    if evo_val_cfg:
        fig = plot_losses(
            line_configs=evo_val_cfg,
            iterations=infer_iterations(evo_val_cfg, "phase_1", architecture_evolution, "val"),
            title="Validation losses for different architecture phases",
            xaxis_title="Iterations",
            yaxis_title="Validation loss",
            yaxis_range=[4.1, 4.8],
            legend_y_anchor="bottom",
            legend_y=0.025,
            legend_x_anchor="left",
            legend_x=0.025,
        )
        export_figure(fig, "07_architecture_evolution_val", out_dir, args.save_html, args.save_svg, args.no_show)


def main() -> None:
    args = parse_args()
    run_comparisons(args)
    print("Loss comparison script finished.")


if __name__ == "__main__":
    main()
