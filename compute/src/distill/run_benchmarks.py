# compatibility shim — module has moved to distill.compute.eval.benchmarks
from distill.compute.eval.benchmarks import *  # noqa: F401, F403
from distill.compute.eval.benchmarks import main  # noqa: F401

if __name__ == "__main__":
    main()
