"""Single-image offline WASM latency / process RSS measurement."""
import argparse
import json
import platform
import sys
import time
from pathlib import Path
import importlib.util
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("vision_eval", ROOT / "ml/evaluation/evaluate.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cpu = platform.processor()
    if sys.platform == "linux":
        cpu = next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    image = v.preprocess(args.image)[None]
    start = time.perf_counter()
    with v.OfflineRuntime() as runtime:
        startup = (time.perf_counter()-start)*1000
        ready_rss = runtime.info["rss_bytes"]
        for _ in range(3):
            runtime.infer(image)
        warm_rss = runtime.last_response["rss_bytes"]
        times, memory = [], []
        for _ in range(20):
            tick = time.perf_counter()
            runtime.infer(image)
            times.append((time.perf_counter()-tick)*1000)
            memory.append(runtime.last_response["rss_bytes"])
        report = {"provider":"single-thread Node ONNX WASM", "device":cpu, "platform":platform.platform(),
                  "node":runtime.info.get("node"), "ort":runtime.info.get("ort"), "image_sha256":v.sha256(args.image),
                  "model_sha256":v.sha256(v.MODEL), "model_bytes":v.MODEL.stat().st_size,
                  "startup_ms":startup, "warmup_calls":3, "warm_calls":len(times),
                  "warm_p50_ms":float(np.percentile(times,50)), "warm_p95_ms":float(np.percentile(times,95)),
                  "warm_times_ms":times, "rss_ready_bytes":ready_rss, "rss_after_warmup_bytes":warm_rss,
                  "rss_after_each_call_bytes":memory, "rss_max_observed_bytes":max(memory+[ready_rss,warm_rss]),
                  "limitations":"RSS is host process resident memory, not browser heap or true peak. Timings include local IPC and file I/O."}
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
