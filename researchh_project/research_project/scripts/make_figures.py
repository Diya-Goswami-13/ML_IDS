import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.plotting import make_all
make_all(sys.argv[1], sys.argv[2])
