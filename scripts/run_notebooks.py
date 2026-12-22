"""Executa notebooks; --save-outputs preserva texto e figuras nas células."""

import base64
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

notebooks = ["01_exploratory_data_analysis.ipynb", "02_reinforcement_learning.ipynb"]
save_outputs = "--save-outputs" in sys.argv[1:]
selected = [
    argument for argument in sys.argv[1:] if argument != "--save-outputs"
] or notebooks
if any(name not in notebooks for name in selected):
    raise SystemExit(f"Notebook desconhecido; opções: {notebooks}")
for name in selected:
    notebook_path = ROOT / "notebooks" / name
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    ns = {"__name__": "__main__", "display": display}
    log = []
    execution_count = 0
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        execution_count += 1
        if save_outputs:
            cell["execution_count"] = execution_count
            cell["outputs"] = []
        out = io.StringIO()
        figures = []

        def save_figures(
            *args, name=name, index=index, figures=figures, cell=cell, **kwargs
        ):
            directory = ROOT / "artifacts" / "figures"
            directory.mkdir(parents=True, exist_ok=True)
            for number in plt.get_fignums():
                path = (
                    directory / f"{Path(name).stem}_cell{index}_{len(figures) + 1}.png"
                )
                plt.figure(number).savefig(path, dpi=120, bbox_inches="tight")
                figures.append(str(path.relative_to(ROOT)))
                if save_outputs:
                    cell["outputs"].append(
                        {
                            "output_type": "display_data",
                            "metadata": {},
                            "data": {
                                "image/png": base64.b64encode(path.read_bytes()).decode(
                                    "ascii"
                                ),
                                "text/plain": str(path.relative_to(ROOT)),
                            },
                        }
                    )
            plt.close("all")

        plt.show = save_figures
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                exec(  # noqa: S102 - trusted repository notebook cells
                    compile("".join(cell["source"]), f"{name}:cell{index}", "exec"), ns
                )
            log.append(
                {
                    "cell": index,
                    "status": "ok",
                    "figures": figures,
                    "text": out.getvalue()[-4000:],
                }
            )
            print(name, index, "ok", flush=True)
        except Exception as exc:  # noqa: BLE001 - report the failed notebook cell
            if save_outputs:
                cell["outputs"].append(
                    {
                        "output_type": "error",
                        "ename": type(exc).__name__,
                        "evalue": str(exc),
                        "traceback": [],
                    }
                )
            log.append(
                {
                    "cell": index,
                    "status": "error",
                    "error": repr(exc),
                    "text": out.getvalue()[-4000:],
                }
            )
            print(name, index, "ERROR", repr(exc), flush=True)
            break
        finally:
            if save_outputs:
                if out.getvalue():
                    cell["outputs"].insert(
                        0,
                        {
                            "output_type": "stream",
                            "name": "stdout",
                            "text": out.getvalue(),
                        },
                    )
                notebook_path.write_text(
                    json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
                    encoding="utf-8",
                )
            plt.close("all")
    dest = ROOT / "artifacts" / (Path(name).stem + "_execution.json")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    if log[-1]["status"] != "ok":
        raise SystemExit(1)
