# compatibility shim — module has moved to distill.compute.training.backends.mlx
from distill.compute.training.backends.mlx import *  # noqa: F401, F403
from distill.compute.training.backends.mlx import main  # noqa: F401

if __name__ == "__main__":
    main()
