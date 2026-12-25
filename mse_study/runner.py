"""Run environments in parallel and keep one resumable file per environment."""
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

from btsim import COLS, simulate

ROOT = Path(__file__).resolve().parent / "results"


def signature(env, policies, seed):
    text = json.dumps([asdict(env), [asdict(p) for p in policies], seed], sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def _chunk(env, policies, seed, reps, mode):
    return reps, np.stack([simulate(env, policies, seed, r, mode=mode) for r in reps])


def load(folder, name):
    f = ROOT / folder / f"{name}.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    return z["data"], str(z["signature"])


def run(folder, cases, seed, workers=2, mode=2, chunk=5, log_every=60):
    """cases: (name, env, policies, reps). Array: replicate x policy x COLS."""
    (ROOT / folder).mkdir(parents=True, exist_ok=True)
    todo, store = [], {}
    for name, env, policies, reps in cases:
        old, sig = load(folder, name), signature(env, policies, seed)
        if old is not None and old[1] != sig:
            raise SystemExit(f"{folder}/{name}: stored results come from another design")
        done = 0 if old is None else len(old[0])
        store[name] = (env, policies, sig, [] if old is None else [(0, old[0])], reps)
        env.mu  # calibrate once in the parent
        for a in range(done, reps, chunk):
            todo.append((name, range(a, min(reps, a + chunk))))
    start = last = time.time()
    left = {}
    for name, _ in todo:
        left[name] = left.get(name, 0) + 1
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_chunk, store[n][0], store[n][1], seed, r, mode): n for n, r in todo}
        for i, f in enumerate(as_completed(futures), 1):
            name = futures[f]
            reps, data = f.result()
            store[name][3].append((reps[0], data))
            left[name] -= 1
            if left[name] == 0:
                env, policies, sig, parts, _ = store[name]
                data = np.concatenate([d for _, d in sorted(parts, key=lambda x: x[0])])
                tmp = ROOT / folder / f".{name}.npz"
                np.savez_compressed(tmp, data=data.astype(np.float64), signature=sig, columns=COLS,
                                    env=json.dumps(asdict(env)), policies=json.dumps([asdict(p) for p in policies]))
                os.replace(tmp, ROOT / folder / f"{name}.npz")
                store[name] = None
            if time.time() - last > log_every:
                last = time.time()
                print(f"{folder}: {i}/{len(todo)} chunks, {last - start:.0f}s, eta {(last - start) / i * (len(todo) - i):.0f}s", flush=True)
    print(f"{folder}: done in {time.time() - start:.0f}s", flush=True)
