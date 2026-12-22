#!/usr/bin/env python3
"""
Orchestrator for PlantDisease:
1. Monitors background RetinaMNIST pipeline (/Research/RetinaMinist).
2. Once RetinaMNIST completes, cleans GPU memory cache.
3. Enters a cooldown period (120 seconds) to ensure optimal GPU thermal state.
4. Step 1 (Smoke test): Executes PlantDisease_Audited_v2_1_Checked.ipynb with QUICK=True
   to verify all components, tables, figures, and Cell 16 (Final Audit Gate).
5. Step 2 (Full paper run): Automatically sets QUICK=False and executes the full run,
   streaming real-time outputs to stdout and log file, and checkpointing the notebook in-place.
6. Verifies all publication-grade outputs, tables, figures, and exports.
"""

import os
import sys
import time
import json
import psutil
import subprocess
import nbformat
from pathlib import Path
from datetime import datetime
from nbclient import NotebookClient

WORKSPACE_DIR = Path("/Research/Plant")
NOTEBOOK_PATH = WORKSPACE_DIR / "PlantDisease_Audited_v2_1_Checked.ipynb"
LOG_FILE = WORKSPACE_DIR / "plantdisease_execution.log"
RETINAMNIST_DIR = Path("/Research/RetinaMinist")
RETINAMNIST_FLAG = RETINAMNIST_DIR / "execution_complete.flag"
RETINAMNIST_LOG = RETINAMNIST_DIR / "retinamnist_execution.log"
BREASTMNIST_DIR = Path("/Research/BrestMinist")
COOLDOWN_SECONDS = 120

def log(msg):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()

def get_gpu_info():
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True
        )
        parts = [p.strip() for p in res.stdout.strip().split(",")]
        return {
            "gpu_util": float(parts[0]),
            "mem_used": float(parts[1]),
            "mem_total": float(parts[2]),
            "temp": float(parts[3]),
            "power": float(parts[4]),
        }
    except Exception:
        return None

def check_retinamnist_done():
    if RETINAMNIST_FLAG.exists():
        return True, f"Found completion flag: {RETINAMNIST_FLAG}"
    # Also verify if orchestrate_retinamnist is still running
    orchestrator_running = False
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
            if "orchestrate_retinamnist_run.py" in cmd:
                orchestrator_running = True
                break
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    if not orchestrator_running and not check_breastmnist_running():
        return True, "No active BreastMNIST/RetinaMNIST orchestrators found"
    return False, "RetinaMNIST still executing or waiting"

def check_breastmnist_running():
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
            if "orchestrate_breastmnist_run.py" in cmd:
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return False

def wait_for_prior_tasks():
    log("=" * 80)
    log("Waiting for prior tasks (BreastMNIST & RetinaMNIST) to finish...")
    log("=" * 80)

    last_log_line = ""
    while True:
        gpu = get_gpu_info()
        gpu_str = f"GPU: {gpu['gpu_util']}% | {int(gpu['mem_used'])}/{int(gpu['mem_total'])} MB | {int(gpu['temp'])}°C | {gpu['power']}W" if gpu else "GPU: N/A"

        # Check RetinaMNIST log if available, else BreastMNIST
        active_log = RETINAMNIST_LOG if RETINAMNIST_LOG.exists() else (BREASTMNIST_DIR / "breastmnist_execution.log")
        if active_log.exists():
            try:
                with open(active_log, "r", encoding="utf-8", errors="replace") as f:
                    lines = [l.strip() for l in f if l.strip()]
                    if lines:
                        last_log_line = lines[-1]
            except Exception:
                pass

        done, reason = check_retinamnist_done()
        log(f"[Monitor] {gpu_str} | Active Log: {last_log_line[:100]}...")

        if done:
            log("=" * 80)
            log(f">>> Prior tasks finished: {reason}!")
            log("=" * 80)
            break

        time.sleep(30)

def clean_gpu_memory():
    log("Cleaning GPU memory and cache...")
    try:
        clean_code = "import torch, gc; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None; print('Cache cleaned')"
        res = subprocess.run([sys.executable, "-c", clean_code], capture_output=True, text=True, check=True)
        log(f"Memory cleanup: {res.stdout.strip()}")
    except Exception as e:
        log(f"Memory cleanup warning: {e}")

class StreamingNotebookClient(NotebookClient):
    def __init__(self, nb, nb_path, log_file, **kwargs):
        super().__init__(nb, **kwargs)
        self.nb_path = nb_path
        self.log_file = log_file

    def emit_log(self, text):
        print(text, flush=True)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(text + "\n")
            f.flush()

    def output(self, outs, msg, display_id, cell_index):
        msg_type = msg["header"]["msg_type"]
        content = msg["content"]
        if msg_type == "stream":
            text = content.get("text", "")
            sys.stdout.write(text)
            sys.stdout.flush()
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(text)
                f.flush()
        elif msg_type == "error":
            trace = "\n".join(content.get("traceback", []))
            sys.stderr.write(trace + "\n")
            sys.stderr.flush()
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write("\nERROR TRACEBACK:\n" + trace + "\n")
                f.flush()
        return super().output(outs, msg, display_id, cell_index)

    def execute_cell(self, cell, index, **kwargs):
        cell_type = cell.get("cell_type", "unknown")
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if cell_type == "code":
            src_first = "".join(cell.get("source", [])).strip().split("\n")[0][:70]
            self.emit_log(f"\n[{now}] >>> Cell {index}/{len(self.nb.cells)} [CODE]: {src_first}...")
        else:
            self.emit_log(f"\n[{now}] >>> Cell {index}/{len(self.nb.cells)} [{cell_type.upper()}]")

        res = super().execute_cell(cell, index, **kwargs)

        with open(self.nb_path, "w", encoding="utf-8") as f:
            nbformat.write(self.nb, f)
        return res

def set_quick_mode(quick_val: bool):
    with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    for cell in nb.cells:
        if cell.cell_type == "code" and "QUICK =" in "".join(cell.source):
            lines = cell.source.splitlines(keepends=True)
            new_lines = []
            for line in lines:
                if line.strip().startswith("QUICK ="):
                    new_lines.append(f"QUICK = {quick_val}                       # Auto-configured by orchestrator\n")
                else:
                    new_lines.append(line)
            cell.source = "".join(new_lines)
            break

    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    log(f"Configured {NOTEBOOK_PATH.name} with QUICK = {quick_val}")

def run_notebook(stage_name="Run"):
    log("=" * 80)
    log(f"Starting {stage_name}: {NOTEBOOK_PATH.name}")
    log("=" * 80)

    os.chdir(WORKSPACE_DIR)

    with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    client = StreamingNotebookClient(
        nb=nb,
        nb_path=NOTEBOOK_PATH,
        log_file=LOG_FILE,
        timeout=18000,
        kernel_name="python3"
    )

    t0 = time.time()
    try:
        client.execute()
        duration = time.time() - t0
        log(f"Notebook execution completed successfully in {duration/60:.2f} minutes.")
        return True
    except Exception as e:
        duration = time.time() - t0
        log(f"Execution failed after {duration/60:.2f} minutes: {e}")
        return False

def verify_results(out_dir_name="results_audited_v2_1"):
    out_dir = WORKSPACE_DIR / out_dir_name
    log("=" * 80)
    log(f"Verifying generated artifacts in {out_dir}...")
    log("=" * 80)

    if not out_dir.exists():
        log(f"ERROR: {out_dir} does not exist!")
        return False

    summary_file = out_dir / "summary.md"
    if summary_file.exists():
        log(f"Summary found:\n{summary_file.read_text(encoding='utf-8')}")

    csv_dir = out_dir / "csv"
    if csv_dir.exists():
        csvs = list(csv_dir.glob("*.csv"))
        log(f"CSVs ({len(csvs)} files): {[c.name for c in csvs]}")

    tables_dir = out_dir / "tables"
    if tables_dir.exists():
        tbls = list(tables_dir.glob("*.tex"))
        log(f"LaTeX Tables ({len(tbls)} files): {[t.name for t in tbls]}")

    figs_dir = out_dir / "figures"
    if figs_dir.exists():
        figs = list(figs_dir.glob("*.png")) + list(figs_dir.glob("*.pdf"))
        log(f"Figures ({len(figs)} files): {[f.name for f in figs]}")

    return True

def main():
    log("PlantDisease Orchestrator started.")

    # Step 1: Wait for prior tasks (BreastMNIST & RetinaMNIST)
    wait_for_prior_tasks()

    # Step 2: Clean GPU memory
    clean_gpu_memory()

    # Step 3: Cooldown period
    log("=" * 80)
    log(f"Entering cooldown period ({COOLDOWN_SECONDS} seconds) to allow GPU recovery...")
    log("=" * 80)
    for remaining in range(COOLDOWN_SECONDS, 0, -20):
        log(f"Cooldown remaining: {remaining}s...")
        time.sleep(20)
    log("Cooldown finished.")

    # Step 4: Smoke Test (QUICK=True)
    log("=" * 80)
    log("STAGE 1: Smoke Test (QUICK = True)")
    log("=" * 80)
    set_quick_mode(True)
    clean_gpu_memory()
    smoke_ok = run_notebook("Smoke Test (QUICK=True)")

    if not smoke_ok:
        log("ERROR: Smoke test failed! Aborting before full run.")
        sys.exit(1)

    log("Smoke test passed! Audit gate satisfied.")
    verify_results("results_audited_v2_1_quick")

    # Step 5: Full Run (QUICK=False)
    clean_gpu_memory()
    time.sleep(10)
    log("=" * 80)
    log("STAGE 2: Full Paper Experiments (QUICK = False)")
    log("=" * 80)
    set_quick_mode(False)
    full_ok = run_notebook("Full Paper Run (QUICK=False)")

    if full_ok:
        verify_results("results_audited_v2_1")
        (WORKSPACE_DIR / "execution_complete.flag").write_text(f"Completed at {datetime.now().isoformat()}\n")
        log("ALL TASKS FINISHED SUCCESSFULLY! PlantDisease Paper Run Complete.")
    else:
        log("Full run encountered errors.")
        sys.exit(1)

if __name__ == "__main__":
    main()
