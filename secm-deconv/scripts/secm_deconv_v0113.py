"""Run the isolated 0.11.3 checkout instead of another installed version."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from secm_deconv.cli import main
if __name__=='__main__':main()
