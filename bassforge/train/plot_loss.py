"""Plot a run's training loss (raw every 25 steps + EMA) to a PNG.

Usage: python bassforge/train/plot_loss.py ~/bassforge-runs/bf_run1/log.jsonl out.png
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    recs = [json.loads(line) for line in open(sys.argv[1])]
    steps = [r["step"] for r in recs]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120)
    ax.plot(steps, [r["loss"] for r in recs], color="#9db4d6", lw=1, label="loss (batch, every 25 steps)")
    ax.plot(steps, [r["ema"] for r in recs], color="#1f4e8c", lw=2.2, label="EMA 0.98")
    ax.set_xlabel("step")
    ax.set_ylabel("v-objective MSE")
    ax.set_title(sys.argv[3] if len(sys.argv) > 3 else "Bassforge LoRA training loss")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(sys.argv[2])


if __name__ == "__main__":
    main()
