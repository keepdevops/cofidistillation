# compatibility shim — module has moved to distill.compute.eval.quality
from distill.compute.eval.quality import *  # noqa: F401, F403
from distill.compute.eval.quality import main  # noqa: F401

if __name__ == "__main__":
    main()
