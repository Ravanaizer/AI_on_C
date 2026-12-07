#!/usr/bin/env python3
"""Запускает ./lenet и пишет всё в MLflow: гиперпараметры, метрики по ходу
обучения, профиль по слоям, артефакты (csv, stdout, исходники).

    pip install mlflow
    python track.py [папка_с_данными]   # по умолчанию — папка, где лежит track.py
    python track.py --build             # сначала пересобрать ./lenet из ../src
    mlflow ui                           # http://127.0.0.1:5000

Папка с данными — та, где лежат data_batch_1..5.bin и test_batch.bin; она
передаётся ./lenet первым аргументом (программа запускается из папки запуска,
поэтому относительные пути к данным там не работают).
"""
import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import mlflow

SRC = ["arch.c", "arch.h", "layers.c", "layers.h", "tensor.c", "tensor.h",
       "dataset.c", "dataset.h", "main.c"]
DATA_FILES = [f"data_batch_{i}.bin" for i in range(1, 6)] + ["test_batch.bin"]


def find_src(here, name):
    """Исходники лежат в ../src и ../include, а не рядом с track.py."""
    for d in (here.parent / "src", here.parent / "include", here):
        if (d / name).exists():
            return d / name
    return None


class Tail:
    """Читает новые полностью записанные строки CSV (C-программа делает fflush на каждую)."""

    def __init__(self, path):
        self.path, self.pos, self.header = Path(path), 0, None

    def rows(self):
        if not self.path.exists():
            return []
        with open(self.path, "r") as f:
            f.seek(self.pos)
            data = f.read()
        if not data:
            return []
        cut = data.rfind("\n") + 1          # неполную последнюю строку оставляем на потом
        self.pos += len(data[:cut].encode())
        out = []
        for line in data[:cut].splitlines():
            cells = line.split(",")
            if self.header is None:
                self.header = cells
            else:
                out.append(dict(zip(self.header, cells)))
        return out


def log_params(run_dir):
    p = run_dir / "params.csv"
    if p.exists():
        with open(p) as f:
            for r in csv.DictReader(f):
                mlflow.log_param(r["key"], r["value"])


def log_profile(run_dir):
    p = run_dir / "profile.csv"
    if not p.exists():
        return
    with open(p) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        name = f"prof/L{r['layer']}_{r['type']}"
        for k in ("fwd_ms", "bwd_ms", "total_pct", "gflops"):
            mlflow.log_metric(f"{name}_{k}", float(r[k]))
    mlflow.log_metric("prof/fwd_ms_per_sample", sum(float(r["fwd_ms"]) for r in rows))
    mlflow.log_metric("prof/bwd_ms_per_sample", sum(float(r["bwd_ms"]) for r in rows))
    try:                                      # столбчатая диаграмма, если есть matplotlib
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labels = [f"{r['layer']}:{r['type']}" for r in rows]
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.bar(labels, [float(r["fwd_ms"]) for r in rows], label="forward")
        ax.bar(labels, [float(r["bwd_ms"]) for r in rows],
               bottom=[float(r["fwd_ms"]) for r in rows], label="backward")
        ax.set_ylabel("ms / sample")
        ax.legend()
        fig.tight_layout()
        fig.savefig(run_dir / "profile.png", dpi=120)
        plt.close(fig)
    except ImportError:
        pass


def main():
    here = Path(__file__).resolve().parent

    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", nargs="?", default=str(here),
                    help="папка с data_batch_*.bin и test_batch.bin")
    ap.add_argument("--binary", default=str(here / "lenet"))
    ap.add_argument("--experiment", default="lenet5-cifar")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--tracking-uri", default=None, help="по умолчанию ./mlruns")
    ap.add_argument("--build", action="store_true", help="пересобрать перед запуском")
    args = ap.parse_args()

    if args.build:
        src = sorted((here.parent / "src").glob("*.c"))
        subprocess.run(["gcc", "-O3", "-march=native", "-Wall",
                        "-I", str(here.parent / "include"), *map(str, src),
                        "-o", "lenet", "-lm"], cwd=here, check=True)

    binary = Path(args.binary).resolve()
    data_dir = Path(args.data_dir).resolve()
    if not binary.exists():
        sys.exit(f"нет бинарника {binary} — запусти с --build")
    missing = [f for f in DATA_FILES if not (data_dir / f).exists()]
    if missing:
        sys.exit(f"в {data_dir} нет файлов: {', '.join(missing)}")
    run_dir = here / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)             # C-программа пишет csv в cwd, поэтому у каждого запуска своя папка

    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    with mlflow.start_run(run_name=args.run_name or run_dir.name):
        mlflow.set_tag("run_dir", str(run_dir))
        mlflow.set_tag("data_dir", str(data_dir))
        try:
            rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=here,
                                          stderr=subprocess.DEVNULL, text=True).strip()
            mlflow.set_tag("git_commit", rev)
        except Exception:
            pass

        out = open(run_dir / "stdout.log", "w")
        proc = subprocess.Popen([str(binary), str(data_dir)], cwd=run_dir,
                                stdout=out, stderr=subprocess.STDOUT)
        t0 = time.time()
        steps, epochs = Tail(run_dir / "training.csv"), Tail(run_dir / "epochs.csv")
        params_done = False

        def drain():
            nonlocal params_done
            if not params_done and (run_dir / "params.csv").exists():
                log_params(run_dir)
                params_done = True
            for r in steps.rows():
                s = int(r["step"])
                for k, v in r.items():
                    if k == "step" or v == "":
                        continue
                    name = "test_acc_quick" if k == "test_acc" else k
                    mlflow.log_metric(name, float(v), step=s)
            for r in epochs.rows():
                e = int(r["epoch"])
                for k, v in r.items():
                    if k != "epoch":
                        mlflow.log_metric(f"epoch/{k}", float(v), step=e)
                print(f"[mlflow] epoch {e}: loss {float(r['train_loss']):.4f} "
                      f"acc {float(r['test_acc']):.4f} val {float(r.get('val_acc', 'nan')):.4f}")
            for r in epochs.rows():
                e = int(r["epoch"])
                for k in ("train_loss", "test_acc", "train_s", "eval_s", "samples_per_s"):
                    mlflow.log_metric(f"epoch/{k}", float(r[k]), step=e)
                print(f"[mlflow] epoch {e}: loss {float(r['train_loss']):.4f} "
                      f"acc {float(r['test_acc']):.4f}  {float(r['samples_per_s']):.0f} samples/s")

        try:
            while proc.poll() is None:
                drain()
                time.sleep(1.0)
        except KeyboardInterrupt:
            proc.terminate()
        proc.wait()
        out.close()
        drain()
        mlflow.log_metric("wall_time_s", time.time() - t0)
        mlflow.log_metric("exit_code", proc.returncode)
        mlflow.set_tag("status", "ok" if proc.returncode == 0 else "failed")

        log_profile(run_dir)
        for f in ("training.csv", "epochs.csv", "params.csv", "profile.csv", "profile.png", "stdout.log"):
            if (run_dir / f).exists():
                mlflow.log_artifact(str(run_dir / f))
        for f in SRC:                        # какой код дал этот результат
            p = find_src(here, f)
            if p:
                mlflow.log_artifact(str(p), artifact_path="src")

        if proc.returncode != 0:             # вывод программы иначе виден только в stdout.log
            print(f"\n[lenet] завершился с кодом {proc.returncode}, конец stdout.log:")
            lines = (run_dir / "stdout.log").read_text(errors="replace").splitlines(True)
            print("".join(lines[-20:]))
            sys.exit(proc.returncode)        # внутри with: запуск получит статус FAILED

    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
