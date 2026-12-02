"""Data-access checks for the explicitly selected offline verification subprocess."""
import atexit
from collections import Counter
import json
import os
import socket
import sys
import threading

def install():
    settings=json.loads(os.environ["DUAL_VERIFY_PATHS"])
    def normalized(path):
        value=os.fsdecode(path)
        if value.startswith("\\\\?\\UNC\\"):value="\\\\"+value[8:]
        elif value.startswith("\\\\?\\"):value=value[4:]
        return os.path.normcase(os.path.abspath(value))
    roots=tuple(normalized(p) for p in settings["allow"])
    log=normalized(settings["log"])
    counts=Counter()
    denied=[]
    socket_state=threading.local()
    original_pair=socket.socketpair
    def local_pair(*args,**kwargs):
        socket_state.in_pair=True
        try:
            return original_pair(*args,**kwargs)
        finally:
            socket_state.in_pair=False
    socket.socketpair=local_pair
    def allowed(value):
        if isinstance(value,int) or value is None:return True
        if os.fsdecode(value).upper() in {"NUL","CON","CONIN$","CONOUT$"}:return True
        full=normalized(value)
        return any(full==r or full.startswith(r+os.sep) for r in roots)
    def hook(name,args):
        if name in ("open","os.listdir","os.scandir","os.chdir"):
            path=args[0] if args else None
            if isinstance(path,(str,bytes)) and not allowed(path):
                if name=="open" and os.fsdecode(path).lower().endswith((".ttf",".otf",".ttc",".afm")):
                    # Matplotlib probes fonts registered by other Windows applications.
                    # Keep the file inaccessible and record the refused attempt.
                    counts["outside_fonts_blocked"]+=1
                elif len(denied)<40:
                    denied.append([name,os.fsdecode(path)])
                raise PermissionError("Outside the offline verification directories: "+repr(path))
            counts["file_events"]+=1
        elif name in ("socket.connect","socket.connect_ex","socket.getaddrinfo","socket.sendto"):
            loopback=settings.get("probe_port")
            if loopback and ((name=="socket.connect" and args[1]==("127.0.0.1",loopback))
                             or (name=="socket.getaddrinfo" and args[0] in ("127.0.0.1",b"127.0.0.1") and str(args[1])==str(loopback))):
                counts["local_probe_socket_events"]+=1
                return
            if (name=="socket.connect" and getattr(socket_state,"in_pair",False)
                    and isinstance(args[1],tuple) and args[1][0] in ("127.0.0.1","::1")):
                counts["asyncio_internal_socketpairs"]+=1
                return
            counts["denied_network_events"]+=1
            raise PermissionError("Network disabled for the offline verification subprocess")
        elif name=="subprocess.Popen":
            counts["child_processes"]+=1
            if not allowed(args[0]):
                denied.append([name,str(args[0])])
                raise PermissionError("Outside the offline verification executable directories: "+str(args[0]))
    def receipt():
        with open(log,"a",encoding="utf-8") as out:
            out.write(json.dumps(dict(pid=os.getpid(),events=dict(counts),denied_files=denied))+"\n")
    sys.addaudithook(hook)
    sys._dual_verify_active=True
    atexit.register(receipt)

if "DUAL_VERIFY_PATHS" in os.environ:
    install()
