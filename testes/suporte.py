from contextlib import contextmanager
from pathlib import Path
from tempfile import gettempdir
from uuid import uuid4


@contextmanager
def diretorio_temporario():
    diretorio = Path(gettempdir()) / f"naive-bayes-{uuid4()}"
    diretorio.mkdir()
    try:
        yield diretorio
    finally:
        for arquivo in diretorio.iterdir():
            arquivo.unlink()
        diretorio.rmdir()
