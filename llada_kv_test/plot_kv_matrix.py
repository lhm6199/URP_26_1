import argparse
from pathlib import Path

import torch


DEFAULT_METRICS = (
    "key_cos_sim",
    "value_cos_sim",
    "kv_cos_sim",
    "cached_token_count",
)


def _load_metrics(path):
    payload = torch.load(path, map_location="cpu")
    if "metrics" not in payload:
        raise KeyError(f"{path} does not contain a 'metrics' entry")
    return payload


def _save_heatmap(metric_name, values, output_path, title=None):
    import matplotlib.pyplot as plt

    data = values.detach().to(dtype=torch.float32).cpu()
    if data.numel() == 0:
        return

    masked_data = data.numpy()

    fig_width = max(8, min(24, data.shape[1] * 0.35))
    fig_height = max(5, min(18, data.shape[0] * 0.12))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    image = ax.imshow(masked_data, aspect="auto", interpolation="nearest", origin = "lower")
    ax.set_title(title or metric_name)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Step")
    ax.set_xticks(range(data.shape[1]))
    ax.set_xticklabels(range(data.shape[1]), rotation=90 if data.shape[1] > 24 else 0)
    fig.colorbar(image, ax=ax, label=metric_name)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _save_layer_mean(metric_name, values, output_path, title=None):
    import matplotlib.pyplot as plt

    data = values.detach().to(dtype=torch.float32).cpu()
    if data.numel() == 0:
        return

    layer_mean = torch.nanmean(data, dim=0)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(layer_mean.numel()), layer_mean.numpy(), marker="o", linewidth=1.5)
    ax.set_title(title or f"{metric_name} layer mean")
    ax.set_xlabel("Layer")
    ax.set_ylabel(metric_name)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _save_step_mean(metric_name, values, output_path, title=None):
    import matplotlib.pyplot as plt

    data = values.detach().to(dtype=torch.float32).cpu()
    if data.numel() == 0:
        return

    step_mean = torch.nanmean(data, dim=1)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(step_mean.numel()), step_mean.numpy(), linewidth=1.5)
    ax.set_title(title or f"{metric_name} step mean")
    ax.set_xlabel("Step")
    ax.set_ylabel(metric_name)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _save_csv(metric_name, values, output_path):
    data = values.detach().to(dtype=torch.float32).cpu()
    header = ",".join(["step"] + [f"layer_{idx}" for idx in range(data.shape[1])])
    rows = [header]
    for step_idx, row in enumerate(data.tolist()):
        rows.append(",".join([str(step_idx)] + [str(value) for value in row]))
    output_path.write_text("\n".join(rows) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Visualize saved LLaDA KV metric tensors.")
    parser.add_argument("metrics_path", type=Path, help="Path to kv_metrics.pt saved by generate(...).")
    parser.add_argument("--output-dir", type=Path, default=Path("kv_metric_plots"), help="Directory for plots and CSVs.")
    parser.add_argument("--metrics", nargs="*", default=list(DEFAULT_METRICS), help="Metric names to visualize.")
    parser.add_argument("--no-csv", action="store_true", help="Do not save per-metric CSV files.")
    args = parser.parse_args()

    payload = _load_metrics(args.metrics_path)
    metrics = payload["metrics"]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for metric_name in args.metrics:
        if metric_name not in metrics:
            print(f"skip missing metric: {metric_name}")
            continue

        values = metrics[metric_name]
        if not torch.is_tensor(values) or values.ndim != 2:
            print(f"skip non-2D metric: {metric_name}")
            continue

        _save_heatmap(metric_name, values, args.output_dir / f"{metric_name}_heatmap.png")
        _save_layer_mean(metric_name, values, args.output_dir / f"{metric_name}_layer_mean.png")
        _save_step_mean(metric_name, values, args.output_dir / f"{metric_name}_step_mean.png")
        if not args.no_csv:
            _save_csv(metric_name, values, args.output_dir / f"{metric_name}.csv")

    metadata = payload.get("metadata", {})
    if metadata:
        metadata_path = args.output_dir / "metadata.txt"
        metadata_path.write_text("\n".join(f"{key}: {value}" for key, value in metadata.items()) + "\n")


if __name__ == "__main__":
    main()
