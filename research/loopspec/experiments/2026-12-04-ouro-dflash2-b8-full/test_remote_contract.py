"""CPU transport, finite-epoch, continuation and fail-closed export contracts."""
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import socket
import struct
import threading
from remote_capture import send_frame, receive_frame, PREFIX, HEADER, MAX_FRAME, FEATURES, CLOSE
from train_epoch import windows, local_slice, cpu_contract
from export_epoch import validate_completion


def protocol():
    payload = random.Random(42).randbytes(2*31*10240*2)
    left,right = socket.socketpair()
    def sender():
        try:
            send_frame(left,FEATURES,9,(2,31,10240),payload)
            send_frame(left,CLOSE,9,(0,0,0))
        finally:left.close()
    t=threading.Thread(target=sender);t.start()
    kind,seq,shape,body=receive_frame(right)
    assert (kind,seq,shape)==(FEATURES,9,(2,31,10240)) and body==payload
    assert receive_frame(right)[0]==CLOSE
    try:receive_frame(right)
    except EOFError:pass
    else:raise AssertionError('EOF accepted')
    right.close();t.join()
    for raw in (PREFIX.pack(MAX_FRAME+1),PREFIX.pack(HEADER.size-1),
        PREFIX.pack(HEADER.size)+HEADER.pack(b'ODF2',FEATURES,1,2,8192,10240,hashlib.sha256(b'').digest()),
        PREFIX.pack(HEADER.size+1)+HEADER.pack(b'ODF2',CLOSE,1,0,0,0,hashlib.sha256(b'x').digest())+b'y'):
        left,right=socket.socketpair();left.sendall(raw);left.close()
        try:receive_frame(right)
        except (ValueError,EOFError):pass
        else:raise AssertionError('Malformed frame accepted')
        right.close()


def epochs():
    cpu_contract()
    for n in (1,7,64,65,137):
        for world in (1,8):
            schedule=windows(n,world,2,4)
            stream=[]
            for epoch in range(3):
                order=list(range(n));random.Random(42+epoch).shuffle(order)
                part=[i for w in schedule for m in w for r in range(world) for i in local_slice(order,m,r,world,2)]
                assert part==order and sorted(part)==list(range(n));stream+=part
            for step in range(len(schedule)*3+1):
                epoch,cursor=divmod(step,len(schedule))
                consumed=epoch*n+min(cursor*world*2*4,n)
                resumed=[]
                for e in range(epoch,3):
                    order=list(range(n));random.Random(42+e).shuffle(order)
                    for w in schedule[cursor if e==epoch else 0:]:
                        for m in w:
                            for r in range(world):resumed+=local_slice(order,m,r,world,2)
                assert stream[consumed:]==resumed


def exports():
    for epochs in (1,2,3):
        recipe=dict(train_rows=137,val_rows=12,total_steps=3*epochs,steps_per_epoch=3,dataset_epochs=epochs)
        outcome=dict(smoke=False,full_epoch=True,epochs_completed=epochs,step_in_epoch=0,step=3*epochs,consumed_samples=137*epochs)
        checkpoint=dict(recipe=recipe,step=3*epochs,consumed_samples=137*epochs,epoch_cursor=epochs,step_in_epoch=0)
        val=dict(full=True,samples=12,step=3*epochs,metrics={'loss':{'value':1.,'denominator':10}})
        validate_completion(outcome,recipe,checkpoint,val)
        for target,key,value in ((0,'smoke',True),(0,'full_epoch',False),(0,'consumed_samples',136),
                                 (0,'epochs_completed',0),(0,'step_in_epoch',1),(2,'epoch_cursor',0),(3,'full',False)):
            args=copy.deepcopy([outcome,recipe,checkpoint,val]);args[target][key]=value
            try:validate_completion(*args)
            except ValueError:pass
            else:raise AssertionError((target,key,value))


if __name__=='__main__':
    protocol();epochs();exports()
    print(json.dumps({'binary_transport':True,'epoch_resume_boundaries':True,'export_fail_closed':True}))
