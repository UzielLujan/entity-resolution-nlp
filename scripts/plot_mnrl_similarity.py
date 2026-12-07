"""Grafica la evolución de la matriz de similitud de un lote MNRL durante la época 1.

Lee los JSON que guarda `dump_mnrl_batch` (opción `--viz` de train_biencoder.py)
en $INER_DATA_ROOT/modeling/outputs/diagnostics/mnrl_batches/<run>/ y dibuja un
heatmap por paso guardado (inicio, mitad y final de la época 1), con una escala
de color común. Solo se usa la clave `similarity_matrix`; los textos de los
registros no se leen.

La figura se guarda en $INER_DATA_ROOT/modeling/outputs/figures/mnrl_batches/.

Uso:
    python scripts/plot_mnrl_similarity.py
    python scripts/plot_mnrl_similarity.py --run BETO_mnrl \\
        --copy-to manuscript/Figuras/mnrl_matriz_entrenamiento.pdf
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from record_linkage.config import DIAGNOSTICS_DIR, FIGURES_DIR

PANEL_TITLES = ["Inicio", "Mitad", "Final"]

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9,
})


def load_matrices(run_dir: Path) -> list[tuple[int, np.ndarray]]:
    """Devuelve [(step, matriz)] ordenado por paso, solo de la época 1."""
    out = []
    for path in sorted(run_dir.glob("epoch01_step*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        out.append((int(data["step"]), np.asarray(data["similarity_matrix"], dtype=float)))
    if not out:
        raise FileNotFoundError(f"No se encontraron JSON de la época 1 en {run_dir}")
    return sorted(out, key=lambda t: t[0])


def plot(matrices: list[tuple[int, np.ndarray]], out_path: Path, scale: str = "full") -> None:
    # Escala divergente centrada en 0: negativos en vino, positivos en petróleo.
    # "full": rango completo de la similitud coseno, [-1, 1].
    # "data": desde el mínimo observado (redondeado hacia abajo a 0.05) hasta 1.
    if scale == "full":
        vmin, ticks_cb = -1.0, [-1.0, -0.5, 0.0, 0.5, 1.0]
    else:
        vmin = float(np.floor(min(m.min() for _, m in matrices) * 20) / 20)
        ticks_cb = [vmin, 0.0, 0.25, 0.5, 0.75, 1.0]
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=1.0)
    cmap = LinearSegmentedColormap.from_list("vino_petroleo", ["#7A2237", "#FFFFFF", "#3B5366"])
    n_panels = len(matrices)
    fig, axes = plt.subplots(
        1, n_panels + 1, figsize=(6.3, 2.35),
        gridspec_kw={"width_ratios": [1] * n_panels + [0.06]},
    )
    n = matrices[0][1].shape[0]
    ticks = [0, n // 2, n - 1] if n > 8 else list(range(n))

    for k, (ax, (step, sim)) in enumerate(zip(axes[:-1], matrices)):
        sns.heatmap(
            sim, ax=ax, norm=norm, cmap=cmap, square=True,
            cbar=(k == n_panels - 1), cbar_ax=axes[-1] if k == n_panels - 1 else None,
            xticklabels=False, yticklabels=False,
        )
        title = PANEL_TITLES[k] if k < len(PANEL_TITLES) else f"Paso {step}"
        ax.set_title(title)
        ax.set_xticks([t + 0.5 for t in ticks], [str(t + 1) for t in ticks])
        ax.set_yticks([t + 0.5 for t in ticks], [str(t + 1) for t in ticks] if k == 0 else [])
        ax.tick_params(length=0)
        if k == 0:
            ax.set_ylabel("Consulta $a_i$")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.5)

    axes[-1].set_yscale("linear")  # espaciado proporcional con TwoSlopeNorm
    axes[-1].set_yticks(ticks_cb)
    axes[-1].set_ylabel("Similitud coseno")
    fig.tight_layout()
    # Etiqueta común del eje x, centrada bajo los heatmaps (sin la barra de color).
    first, last = axes[0].get_position(), axes[n_panels - 1].get_position()
    fig.text((first.x0 + last.x1) / 2, first.y0 - 0.085, "Registro $b_j$",
             ha="center", va="top")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", default="beto_mnrl_hpc_baseline",
                        help="Nombre de la carpeta en diagnostics/mnrl_batches/")
    parser.add_argument("--scale", choices=["full", "data"], default="full",
                        help="full: escala [-1, 1]; data: desde el mínimo observado hasta 1")
    parser.add_argument("--copy-to", default=None,
                        help="Ruta adicional donde copiar el PDF (p. ej. manuscript/Figuras/...)")
    args = parser.parse_args()

    run_dir = DIAGNOSTICS_DIR / "mnrl_batches" / args.run
    matrices = load_matrices(run_dir)
    for step, sim in matrices:
        off = sim[~np.eye(len(sim), dtype=bool)]
        top1 = int((sim.argmax(axis=1) == np.arange(len(sim))).sum())
        print(f"  paso {step:5d} | diag={np.diag(sim).mean():.3f} | "
              f"fuera={off.mean():.3f} | top-1={top1}/{len(sim)}")

    out_path = FIGURES_DIR / "mnrl_batches" / f"{args.run}_{args.scale}.pdf"
    plot(matrices, out_path, args.scale)
    print(f"Figura guardada en {out_path}")
    if args.copy_to:
        dest = Path(args.copy_to)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(out_path, dest)
        print(f"Copia en {dest}")


if __name__ == "__main__":
    main()
