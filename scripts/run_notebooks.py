"""Execute each notebook in a fresh kernel and save outputs (also on failure)."""
from pathlib import Path
import argparse, os, sys, time, json
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
ROOT=Path(__file__).resolve().parent.parent
os.environ['MPLCONFIGDIR']=str(ROOT/'.cache'/'matplotlib')
os.environ['IPYTHONDIR']=str(ROOT/'.cache'/'ipython')
os.environ['JUPYTER_RUNTIME_DIR']=str(ROOT/'.cache'/'jupyter')
for name in ['matplotlib','ipython','jupyter']: (ROOT/'.cache'/name).mkdir(parents=True,exist_ok=True)
parser=argparse.ArgumentParser()
parser.add_argument('notebooks',nargs='*')
args=parser.parse_args()
paths=[ROOT/n for n in args.notebooks] if args.notebooks else sorted(ROOT.glob('lab_*.ipynb'))
for path in paths:
    print('START',path.name,flush=True)
    nb=nbformat.read(path,4)
    for cell in nb.cells:
        if cell.cell_type=='code': cell.outputs=[]; cell.execution_count=None
    km=KernelManager(kernel_name='python3')
    km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    start=time.monotonic()
    def on_cell_start(cell,cell_index,**kwargs):
        if cell.cell_type=='code': print(f'  cell {cell_index}',flush=True)
    client=NotebookClient(nb,timeout=3600,km=km,resources={'metadata':{'path':str(ROOT)}},on_cell_start=on_cell_start)
    try:
        client.execute()
    finally:
        nbformat.write(nb,path)
        if km.has_kernel:
            km.shutdown_kernel(now=True)
    elapsed=time.monotonic()-start
    print(f'DONE {path.name}: {elapsed:.1f}s',flush=True)
