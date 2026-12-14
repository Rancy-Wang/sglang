"""Pin the newly exported drafter without editing the frozen 120-group queue."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from campaign import jobs, key, read
from prompts import DATASETS, MODELS, model_path, save
from safety import HOST, identity, run_root
from watch_claims import PAPER, SHA

MODEL = MODELS[1]
METHODS = ("dflash2", "lcsh-dflash2")
DRAFT = Path.home() / "models" / (MODEL + "-DFlash2")
TRAIN_TARGET = Path.home() / "models" / MODEL
MANIFEST = "0586e851d1d3aca313f7cb45001337a9422e649f0d32ef460e02cde8481fa6ec"
WEIGHT = "b0425e9305dcb921112d8fd8390f65a3f240c6baae26bc1ac456bc5a269b9ce2"
TARGET = "6730581fd366f6d1689728c61637520228385cdfc17c0b24f19aa840b00565fb"
EXTRA = PAPER / ("ouro14-dflash2-" + WEIGHT[:12])


def checksum(path):
    tag = path.stat()
    with path.open("rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
    end = path.stat()
    if (
        tag.st_ino != end.st_ino
        or tag.st_dev != end.st_dev
        or tag.st_size != end.st_size
        or tag.st_mtime_ns != end.st_mtime_ns
        or tag.st_ctime_ns != end.st_ctime_ns
    ):
        raise ValueError("Changed during verification")
    return value


def verify_draft(directory):
    path = directory / "export-manifest.json"
    if directory != DRAFT or directory.resolve() != DRAFT or checksum(path) != MANIFEST:
        raise ValueError("Unreviewed Ouro-1.4B export")
    manifest = read(path)
    files = manifest["artifacts"]
    if (
        manifest["full_epoch"] is not True
        or manifest["global_step"] != 13961
        or manifest["consumed_samples"] != manifest["train_rows"]
        or manifest["target_model_path"] != str(TRAIN_TARGET)
        or manifest["total_ut_steps"] != 4
        or manifest["physical_layers"] != 24
        or manifest["target_layer_ids"] != [1, 6, 11, 16, 21]
        or files["model.safetensors"] != WEIGHT
        or "config.json" not in files
        or {p.name for p in directory.glob("*.safetensors")} != {"model.safetensors"}
    ):
        raise ValueError("Incomplete or incompatible export")
    for name, digest in files.items():
        item = directory / name
        if (
            item.parent != directory
            or item.resolve() != item
            or checksum(item) != digest
        ):
            raise ValueError(("Draft artifact mismatch", name))


def verify_targets():
    verify_draft(DRAFT)
    source = model_path(MODEL)
    for name in (
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "merges.txt",
        "vocab.json",
        "configuration_ouro.py",
        "modeling_ouro.py",
    ):
        digest = checksum(source / name)
        if digest != checksum(TRAIN_TARGET / name) or (
            name == "model.safetensors" and digest != TARGET
        ):
            raise ValueError(("Training and serving targets differ", name))


def paired(base, spec, env):
    folder = base / key(spec)
    if not (folder / "binding.json").exists():
        return "", "", "waiting_for_binding"
    binding = read(folder / "binding.json")
    host, uuid = binding["host"], binding["uuid"]
    if (
        binding != {**spec, "host": host, "uuid": uuid, "env": env}
        or host not in ("a12", "a13")
        or not uuid.startswith("GPU-")
        or env["sha"] != SHA
    ):
        raise ValueError("Unapproved pairing")
    batch = spec["batch"]
    tail = DATASETS[spec["datasets"][0]][2] % batch
    for cohort, actual in (("full", batch), ("tail", tail)):
        if not actual:
            continue
        sub = folder / cohort
        if not (sub / "job.json").is_file():
            return host, uuid, "waiting_for_inputs"
        job = read(sub / "job.json")
        if job != {
            **binding,
            "requested_batch": batch,
            "batch": actual,
            "input_sha256": checksum(sub / "cases.json"),
        }:
            raise ValueError("Input or binding drift")
        for method in ("ar", "lcs"):
            done = sub / method / "done.json"
            if not done.is_file():
                return host, uuid, "waiting_for_" + method
            service = read(sub / method / "launch.json")
            if (
                read(done) != {"ok": True}
                or service["uuid"] != uuid
                or service["host"] != host
                or service["command"][1:3] != ["-m", "sglang.launch_server"]
            ):
                raise ValueError("Missing paired service evidence")
    return host, uuid, "base_ready"


def ledger(env):
    for spec in jobs(True):
        if spec["model"] != MODEL:
            continue
        host, uuid, state = paired(PAPER, spec, env)
        yield {
            "group": key(spec),
            "dataset": spec["datasets"][0],
            "batch": spec["batch"],
            "mode": "sampling" if spec["sampling"] else "greedy",
            "host": host,
            "gpu_uuid": uuid,
            "base": state,
            "methods": "|".join(METHODS),
            "draft_sha256": WEIGHT,
            "target_sha256": TARGET,
            "engine_sha": SHA,
        }


def inspect(write):
    from bench import service_command
    from report import csv_file, require_gate

    env = identity()
    if (
        env["sha"] != SHA
        or run_root(SHA, True) != PAPER
        or EXTRA.resolve() != EXTRA
        or read(PAPER / "approval.json")["env"] != env
    ):
        raise ValueError("Wrong paper campaign")
    require_gate(env)
    verify_targets()
    for batch in (1, 2, 4, 8, 16):
        for method, algorithm in zip(METHODS, ("DFLASH", "LCSH"), strict=True):
            cmd = service_command(MODEL, method, 12345, batch, 768)
            for flag, wanted in (
                ("--model-path", str(model_path(MODEL))),
                ("--speculative-draft-model-path", str(DRAFT)),
                ("--speculative-algorithm", algorithm),
                ("--ouro-decode-profile", "optimized"),
            ):
                if cmd[cmd.index(flag) + 1] != wanted:
                    raise ValueError("Unexpected service command")
    rows = list(ledger(env))
    if len({r["group"] for r in rows}) != len(rows) or len(rows) != 30:
        raise ValueError("Invalid addendum")
    if write:
        save(
            EXTRA / f"verified-{HOST}.json",
            {
                "env": env,
                "host": HOST,
                "draft": WEIGHT,
                "target": TARGET,
                "export": MANIFEST,
            },
        )
        if HOST == "a12":
            csv_file(EXTRA / "base-eligibility.csv", rows)
    print(HOST, len(rows), Counter(r["base"] for r in rows), "draft", WEIGHT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    inspect(parser.parse_args().write)
