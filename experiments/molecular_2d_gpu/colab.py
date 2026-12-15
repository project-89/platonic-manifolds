"""Build the interactive notebook or run one bounded, uniquely named Colab session."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import secrets
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT/"notebooks/molecular_2d_qwen_colab.ipynb"
BUNDLE = ROOT/"results/molecular_2d_gpu/m2d_i4_gpu.zip"
SHA = "ec63431aecd2aadcf6bd4d471f44467336ef88ae54ef53d12b57a0b37f6c667d"
ORDER = ["1.5","0.5","3","7","14","32"]

# The CLI and interactive notebook use the same setup and per-model code.
SETUP = '''
import hashlib, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
root = Path("/content/m2d_i4")
archive = Path("/content/m2d_i4_gpu.zip")
if hashlib.sha256(archive.read_bytes()).hexdigest()!=EXPECTED_SHA:
    raise ValueError("Input bundle checksum mismatch")
root.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    z.extractall(root)
env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
           HF_HUB_DOWNLOAD_TIMEOUT="120", TOKENIZERS_PARALLELISM="false")
subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,memory.free","--format=csv"],check=True)
subprocess.run([sys.executable,"-m","pip","install","-q","transformers==4.57.6",
                "accelerate==1.12.0","huggingface-hub==0.36.0","tokenizers==0.22.2",
                "safetensors>=0.5.3","scipy>=1.13"],check=True)
sizes = json.loads((root/"models.json").read_text())
print("Input checks passed. Available sizes in billions",list(sizes))
'''

RUN = '''
def run_one(size):
    result = root/("qwen-"+size)
    if result.exists() and not (result/"run.json").exists():
        raise RuntimeError("Incomplete prior run. Preserve its directory and use a fresh runtime.")
    if not result.exists():
        # Each checkpoint lives in a disposable weight cache. Retain experiment files.
        import tempfile
        if shutil.disk_usage(root).free < sizes[size]["weight_bytes"] + 3*2**30:
            raise RuntimeError("Insufficient free disk for this checkpoint")
        with tempfile.TemporaryDirectory(prefix="m2d-weights-",dir=root) as cache:
            child = dict(env,HF_HUB_CACHE=cache,HF_XET_CACHE=cache+"/xet")
            subprocess.run([sys.executable,"-u",str(root/"ladder.py"),size,str(result)],
                           env=child,check=True)
    meta = json.loads((result/"run.json").read_text())
    if meta["bundle_sha256"]!=hashlib.sha256((root/"bundle.json").read_bytes()).hexdigest():
        raise ValueError("Different bundle")
    if meta["scores_sha256"]!=hashlib.sha256((result/"scores.npz").read_bytes()).hexdigest():
        raise ValueError("Score checksum mismatch")
    completed = [root/("qwen-"+s) for s in ORDER if (root/("qwen-"+s)/"run.json").is_file()]
    text = subprocess.check_output([sys.executable,str(root/"report.py"),*map(str,completed)],
                                   text=True,env=env)
    summary = json.loads(text)
    (result/"progress.json").write_text(text)
    for key in ("state","raw_name","gain"):
        row = summary["models"][size][key]["arms"]
        print(size,key,"live",round(row["live"]["mean"],4),
              "wrong donor",round(row["live_donor"]["mean"],4),flush=True)
    return shutil.make_archive(str(result),"zip",root_dir=result)
'''


def setup():
    return f"EXPECTED_SHA={SHA!r}\nORDER={ORDER!r}\n"+SETUP+RUN


def notebook():
    cells = []
    def cell(kind,source):
        c = dict(cell_type=kind,id="m2d-"+str(len(cells)),metadata={},
                 source=source.strip().splitlines(keepends=True))
        if kind=="code":
            c.update(execution_count=None,outputs=[])
        cells.append(c)
    cell("markdown","""# Molecular identity across Qwen2.5 sizes

**PRELIMINARY / EXPLORATORY** · Compare frozen base models on 21 matched
three-drug sets. The 768 references, 256D readout and early subject span
stay fixed. The same compounds appeared in I4. This pilot tests the
sensitivity to model size on a development panel.

Select a BF16 GPU runtime. This consumes Colab compute units. Upload only
the supplied `m2d_i4_gpu.zip` when prompted. It contains derived ChEMBL
inputs and the frozen protocol. The checkpoints are public and require
no Drive mount or credentials. Each run downloads one checkpoint at a
time. The runner requires its weight size plus 4 GiB of available GPU
memory. Start with 1.5B before increasing the upper limit.""")
    cell("code",'''from google.colab import files
from pathlib import Path
uploaded = files.upload()
if len(uploaded)!=1:
    raise ValueError("Select the single m2d_i4_gpu.zip file")
Path("/content/m2d_i4_gpu.zip").write_bytes(next(iter(uploaded.values())))''')
    cell("code",setup())
    cell("markdown","""## Choose a limit

The 1.5B setting checks one model. The 7B setting also evaluates 0.5B,
3B and 7B. Treat 14B and 32B as separate extensions on larger GPUs.
Each completed model produces a ZIP with raw scores, metadata and a
cumulative report. Keep all ZIPs. Repeating this cell in the same
runtime reuses finished model directories.""")
    cell("code",'''through = "1.5" # @param ["1.5", "3", "7", "14", "32"]
for size in ORDER[:ORDER.index(through)+1]:
    files.download(run_one(size))''')
    cell("markdown","""## Interpret the results

Each drug takes a turn as donor. Compare nearest native state, raw
three-way name choice and gain over the unpatched host against the
unrelated donor and shuffled map. Read the paired intervals in
`progress.json`. Disconnect and delete the runtime when the downloads
have finished to stop further GPU charges.""")
    return dict(nbformat=4,nbformat_minor=5,
                metadata=dict(accelerator="GPU",colab=dict(name=NOTEBOOK.name),
                              kernelspec=dict(name="python3",display_name="Python 3")),cells=cells)


def run_session(through,gpu,minutes,out):
    if sha256(BUNDLE.read_bytes()).hexdigest()!=SHA:
        raise ValueError("Input archive changed")
    out.mkdir()
    session = "m2d-"+secrets.token_hex(6)
    cli = ["colab","--auth=adc"]
    limit = time.monotonic()+60*minutes

    def call(command,*args):
        remaining = limit-time.monotonic()
        if remaining<=0:
            raise TimeoutError("Session time limit")
        subprocess.run([*cli,command,"-s",session,*map(str,args)],check=True,timeout=remaining)

    def execute(name,code):
        script = out/(name+".py")
        script.write_text(code)
        call("exec","-f",script,"--timeout","0")

    print("Starting",session,gpu,"up to",minutes,"minutes",flush=True)
    try:
        call("new","--gpu",gpu)
        call("upload",BUNDLE,"/content/m2d_i4_gpu.zip")
        execute("setup",setup())
        for size in ORDER[:ORDER.index(through)+1]:
            execute("run-"+size,"if 'run_one' not in globals():\n    exec("+repr(setup())+")\n"
                    +f"print(run_one({size!r}))\n")
            dest = out/("qwen-"+size+".zip")
            call("download","/content/m2d_i4/"+dest.name,dest)
            print(dest.name,sha256(dest.read_bytes()).hexdigest(),flush=True)
    finally:
        # Only our unique session. Keep all local receipts on failure.
        subprocess.run([*cli,"stop","-s",session],timeout=90,check=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action",required=True)
    actions.add_parser("notebook")
    run = actions.add_parser("run")
    run.add_argument("out",type=Path)
    run.add_argument("--through",choices=["1.5","3","7","14","32"],required=True)
    run.add_argument("--gpu",choices=["L4","G4","A100","H100"],required=True)
    run.add_argument("--minutes",type=int,choices=range(1,61),required=True)
    opt = cli.parse_args()
    if opt.action=="run":
        run_session(opt.through,opt.gpu,opt.minutes,opt.out)
    else:
        NOTEBOOK.write_text(json.dumps(notebook(),indent=1,ensure_ascii=False)+"\n")
