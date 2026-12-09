# compatibility shim — module has moved to distill.compute.training.backends.unsloth
from distill.compute.training.backends.unsloth import *  # noqa: F401, F403
from distill.compute.training.backends.unsloth import main  # noqa: F401

if __name__ == "__main__":
    main()
