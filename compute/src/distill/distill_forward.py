# compatibility shim — module has moved to distill.compute.training.backends.forward
from distill.compute.training.backends.forward import *  # noqa: F401, F403
from distill.compute.training.backends.forward import main  # noqa: F401

if __name__ == "__main__":
    main()
