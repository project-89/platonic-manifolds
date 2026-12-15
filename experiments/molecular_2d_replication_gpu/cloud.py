"""One bounded large-GPU session. Transfer the I5 ZIP and return verified raw archives."""
from hashlib import sha256
from pathlib import Path
import secrets
import subprocess
import sys
import time
from zipfile import ZipFile

from experiments.molecular_2d_gpu.colab import SETUP
from .panel import clean, digest

CHUNK = 9*1024**2
INSTALL = SETUP.replace("m2d_i4_gpu.zip","i5.zip").replace("m2d_i4","i5")
RUN = '''
def evaluate(size):
    import tempfile
    result = root/("qwen-"+size)
    if shutil.disk_usage(root).free < sizes[size]["weight_bytes"]+4*2**30:
        raise RuntimeError("Insufficient space")
    with tempfile.TemporaryDirectory(prefix="weights-",dir=root) as cache:
        child = dict(env,HF_HUB_CACHE=cache,HF_XET_CACHE=cache+"/xet")
        cmd = [sys.executable,"-u",str(root/"ladder.py"),size,str(result),"--batch","16"]
        with subprocess.Popen(cmd,env=child,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as p:
            for line in p.stdout:
                print(line[-500:].rstrip(),flush=True)
            if p.wait():
                raise RuntimeError("Recipient failed")
    meta = json.loads((result/"run.json").read_text())
    if meta["scores_sha256"]!=hashlib.sha256((result/"scores.npz").read_bytes()).hexdigest():
        raise ValueError("Raw scores changed")
    data = Path(shutil.make_archive(str(result),"zip",root_dir=result)).read_bytes()
    parts = [data[i:i+CHUNK] for i in range(0,len(data),CHUNK)]
    for i,part in enumerate(parts):
        (root/(size+"-"+str(i)+".bin")).write_bytes(part)
    (root/(size+".txt")).write_text(str(len(parts))+" "+hashlib.sha256(data).hexdigest())
    print(size,len(parts),"chunks ready",flush=True)
'''


def setup(count,pin):
    return (f"EXPECTED_SHA={pin!r}\nCHUNK={CHUNK}\nfrom pathlib import Path\n"
            f"Path('/content/i5.zip').write_bytes(b''.join(Path('/content/input-'+str(i)+'.bin').read_bytes() for i in range({count})))\n"
            + INSTALL + RUN)


def launch(bundle, out, gpu="A100", checkpoint=None):
    high_mem = gpu.endswith("-high")
    gpu = gpu.removesuffix("-high")
    if gpu not in ("A100","G4","H100","L4"):
        raise ValueError("Use a large BF16 GPU")
    clean()
    pin = digest(bundle)
    if pin!=bundle.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Unpinned upload")
    sizes = ("7",) if gpu=="L4" else ("7","14")
    if checkpoint is not None:
        if checkpoint not in sizes:
            raise ValueError("Checkpoint unavailable for requested GPU")
        sizes = (checkpoint,)
    out.mkdir()
    session = "m2d-i5-"+secrets.token_hex(5)
    cli = ["colab","--auth=adc"]
    deadline = time.monotonic()+45*60

    def call(command,*args):
        remaining = deadline-time.monotonic()
        if remaining<=0:
            raise TimeoutError("45 minute bound reached")
        subprocess.run([*cli,command,"-s",session,*map(str,args)],check=True,timeout=remaining)

    def execute(name,code):
        script = out/(name+".py")
        script.write_text(code)
        call("exec","-f",script,"--timeout","0")

    def get(name):
        dest = out/name
        for attempt in range(2):
            try:
                call("download","/content/i5/"+name,dest)
                return dest
            except subprocess.CalledProcessError:
                if attempt:
                    raise

    chunks = []
    with bundle.open("rb") as f:
        while block:=f.read(CHUNK):
            dest = out/f"input-{len(chunks)}.bin"
            dest.write_bytes(block)
            chunks.append(dest)
    init = setup(len(chunks),pin)
    compile(init,"setup","exec")
    print("Starting",session,pin,flush=True)
    try:
        call("new","--gpu",gpu,*(["--high-mem"] if high_mem else []))
        for chunk in chunks:
            call("upload",chunk,"/content/"+chunk.name)
        execute("setup",init)
        # L4 fits the 7B checkpoint only. Never lower the precision for 14B.
        for size in sizes:
            execute("run-"+size,"if 'evaluate' not in globals():\n    exec("+repr(init)+")\n"
                    +f"evaluate({size!r})\n")
            n,expected = get(size+".txt").read_text().split()
            raw = b"".join(get(f"{size}-{i}.bin").read_bytes() for i in range(int(n)))
            path = out/f"qwen-{size}.zip"
            path.write_bytes(raw)
            if sha256(raw).hexdigest()!=expected:
                raise ValueError("Download changed")
            with ZipFile(path) as z:
                if z.testzip() is not None:
                    raise ValueError("Archive damaged")
            print(path.name,expected,flush=True)
    finally:
        subprocess.run([*cli,"stop","-s",session],check=True,timeout=90)


if __name__=="__main__":
    launch(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
