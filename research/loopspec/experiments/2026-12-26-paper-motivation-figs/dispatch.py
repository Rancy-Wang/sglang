"""One controller per host on the shared experiment filesystem. No SSH or signals."""
import csv
import io
import json
import os
from pathlib import Path
import socket
import subprocess as sp
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
HOST = socket.gethostname().split(".")[0].lower()
EXP = Path.home() / "experiments/loopspec"
OPT = HERE.parent / "2026-12-26-lcsh-opt4-ablation"


def run(*cmd):
    return sp.check_output(cmd, text=True, timeout=40)


def save(path, obj):
    tmp = path.with_suffix(".new-"+HOST)
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def census():
    def query(arg):
        return list(csv.reader(io.StringIO(run("nvidia-smi","--query-"+arg,
                 "--format=csv,noheader,nounits")), skipinitialspace=True))
    pmon = run("nvidia-smi","pmon","-c","1")
    pids = {i: [] for i in range(8)}
    for line in pmon.splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            i,pid,*_ = line.split()
            pids[int(i)].append(pid)
    apps = query("compute-apps=gpu_uuid,pid")
    cards = query("gpu=index,uuid,memory.used,utilization.gpu")
    assert len(cards)==8 and len(set(x[1] for x in cards))==8
    assert {int(x[0]) for x in cards} == set(range(8))
    used = {u for u,_ in apps}
    assert used.issubset({c[1] for c in cards})
    free = {str(i):u for i,u,mem,util in cards if int(i) != {"a12":1,"a13":0}[HOST]
            and pids[int(i)] == ["-"] and u not in used and int(util)==0
            and int(mem) < (4 if HOST=="a12" else 32)}
    return dict(cards=cards,apps=apps,pmon=pmon,mem=run("free","-m"),ports=run("ss","-lntH"),
                host=HOST,free=free,ts=time.time())


def main(batch, *jobs):
    assert HOST in ("a12","a13") and jobs and len(set(jobs))==len(jobs)
    other = "a13" if HOST == "a12" else "a12"
    root = EXP / (OPT.name if jobs[0].startswith("opt-") else HERE.name) / batch
    root.mkdir(exist_ok=True,parents=True)
    sha = run("git","-C",str(REPO),"rev-parse","HEAD").strip()
    assert sha==os.environ["EXPECTED_SHA"]
    assert not run("git","-C",str(REPO),"status","--porcelain","--untracked-files=no")
    assert Path(os.environ["PYTHONPATH"]) == REPO/"python"
    active = {}
    print(HOST,sha,os.getpid(),jobs,flush=True)
    while True:
        for i,(proc,folder) in list(active.items()):
            if proc.poll() is not None:
                save(folder/"exit.json",dict(returncode=proc.returncode,ts=time.time()))
                print(time.ctime(),i,folder,proc.returncode,flush=True)
                del active[i]
        pending = [j for j in jobs if not (root/j).exists()]
        # Opt groups start several servers in order, each requiring a new
        # two-host inventory even when the peer has no local assignments.
        if jobs[0].startswith("opt-"):
            pending = [j for j in pending if not j.startswith("opt-") or "-gate-" in j or
                       (root/("opt-"+j.split("-")[1]+"-gate-8")/"pass.json").exists()]
            if not pending and not active and all(
                not (root/j).exists() or (root/j/"exit.json").exists() for j in jobs
            ):
                return
        elif not pending and not active:
            return
        try:
            live = census()
            save(root/(HOST+".json"),live)
            peer = root/(other+".json")
            if pending and peer.exists():
                remote = json.loads(peer.read_bytes())
                if remote["host"] != other or abs(time.time()-remote["ts"])>10:
                    time.sleep(2)
                    continue
                for i,u in live["free"].items():
                    if i in active:
                        continue
                    todo = next((j for j in pending if not (root/j).exists()
                                 and (not j.startswith("B-") or HOST=="a13")),None)
                    if not todo:
                        break
                    port = 25800 + int(i)*100
                    with socket.socket() as sock:
                        sock.bind(("127.0.0.1",port))
                    if abs(time.time()-remote["ts"])>10 or abs(time.time()-live["ts"])>5:
                        break
                    # A second local NVML check closes the gap to process launch.
                    if run("nvidia-smi","-i",u,"--query-compute-apps=pid","--format=csv,noheader").strip():
                        continue
                    folder = root/todo
                    try:
                        folder.mkdir()
                    except FileExistsError:
                        continue
                    pending.remove(todo)
                    task,*parts = todo.split("-")
                    program = OPT/"run.py" if task=="opt" else HERE/"native.py"
                    argv = [sys.executable,"-u",str(program),*(([task] if task!="opt" else [])+parts),str(port)]
                    env = dict(os.environ,CUDA_VISIBLE_DEVICES=u,JOB_DIR=str(folder),GPU_INDEX=i,
                               SGLANG_CACHE_DIR=str(root/"cache"/u),SGLANG_DISABLE_LEAN_ATTENTION="1",
                               SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS="1")
                    info = dict(host=HOST,uuid=u,index=i,sha=sha,local=live,peer=remote,
                                command=argv,ts=time.time())
                    save(folder/"admission.json",info)
                    with (folder/"job.log").open("w") as log:
                        proc=sp.Popen(argv,env=env,stdout=log,stderr=sp.STDOUT,
                                      cwd=REPO,stdin=sp.DEVNULL,start_new_session=True)
                    active[i]=(proc,folder)
                    save(folder/"pid.json",dict(host=HOST,pid=proc.pid))
                    print(time.ctime(),i,todo,proc.pid,flush=True)
        except Exception:
            traceback.print_exc()
        time.sleep(3)


if __name__=="__main__":
    main(*sys.argv[1:])
