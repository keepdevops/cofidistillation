# compatibility shim — module has moved to distill.compute.orchestration.cache_models
from distill.compute.orchestration.cache_models import *  # noqa: F401, F403
from distill.compute.orchestration.cache_models import main  # noqa: F401

if __name__ == "__main__":
    main()
