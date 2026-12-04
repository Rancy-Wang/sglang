"""Read-only monitor owned by the tmux job; JSONL stays in task root."""
import argparse
import json
from pathlib import Path
import shutil
import socket
import subprocess
import time

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    while True:
        row=dict(time=time.time(),host=socket.gethostname(),root_free_bytes=shutil.disk_usage('/').free,
                 homes_free_bytes=shutil.disk_usage(a.run.parent).free)
        for key,cmd in [('gpu',['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader']),
                        ('tmux',['tmux','list-sessions']),('ib_tcp',['ss','-tin','dst','10.0.1.170']),
                        ('host_memory',['free','-b'])]:
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=15);row[key]=r.stdout;row[key+'_exit']=r.returncode
        f=a.run/'training.jsonl'
        if f.exists():
            with f.open('rb') as stream:
                stream.seek(max(0,f.stat().st_size-65536));lines=stream.read().splitlines()
            if lines:
                try:row['training']=json.loads(lines[-1])
                except json.JSONDecodeError:row['partial_last_line']=True
        with a.output.open('a') as out:out.write(json.dumps(row)+'\n')
        time.sleep(30)

if __name__=='__main__':main()
