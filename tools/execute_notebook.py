"""Execute the project notebook in place and report which cell fails."""

import sys
import traceback
from pathlib import Path

import nbformat
from nbclient import NotebookClient

BASE_DIR = Path(__file__).resolve().parent.parent
NB_PATH = BASE_DIR / "notebooks" / "Data_Mining_Final_Project.ipynb"

if sys.platform == "win32" and sys.version_info < (3, 14):
    # ZeroMQ needs selector callbacks for a Jupyter kernel on Windows.
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

nb = nbformat.read(str(NB_PATH), as_version=4)
client = NotebookClient(nb, timeout=1200, kernel_name="python3",
                        resources={"metadata": {"path": str(NB_PATH.parent)}})

with client.setup_kernel():
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        first_line = cell.source.strip().splitlines()[0][:70] if cell.source.strip() else ""
        print(f"cell {i}: {first_line}", flush=True)
        try:
            client.execute_cell(cell, i)
        except Exception:
            print(f"\n*** FAILED at cell {i} ***\n")
            traceback.print_exc()
            sys.exit(1)

nbformat.write(nb, str(NB_PATH))
print("Notebook executed OK:", NB_PATH)
