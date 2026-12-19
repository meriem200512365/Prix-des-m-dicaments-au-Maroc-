"""Lance le simulateur de flux ET le job Spark Structured Streaming.

    python scripts/run_streaming.py                    # construit le data lake principal
    python scripts/run_streaming.py --mode demo        # démo avec scoring ML de chaque lot
"""
import argparse
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.stream_simulator import simulate  # noqa: E402
from src.config import MODES, get_spark  # noqa: E402
from src.streaming_job import reset_dirs, run_stream  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="build", choices=MODES)
    ap.add_argument("--batches", type=int, default=12)
    ap.add_argument("--delay", type=float, default=1.0, help="secondes entre deux lots")
    a = ap.parse_args()

    reset_dirs(a.mode)
    spark = get_spark("Streaming_" + a.mode)
    cfg = MODES[a.mode]
    cfg["stream_in"].mkdir(parents=True, exist_ok=True)

    # Le dossier surveillé doit exister avant de démarrer la requête ; le simulateur le remplit ensuite.
    t = threading.Thread(target=simulate, args=(cfg["stream_in"], a.batches, a.delay), daemon=True)
    t.start()
    import time; time.sleep(0.5)
    state = run_stream(spark, a.mode, a.batches, trigger_seconds=1, score=(a.mode == "demo"))
    t.join()
    print(f"Terminé : {state['done']} lots, {state['total']} médicaments dans le data lake.")
    spark.stop()


if __name__ == "__main__":
    main()
