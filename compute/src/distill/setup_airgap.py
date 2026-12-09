# compatibility shim — module has moved to distill.compute.orchestration.setup_airgap
from distill.compute.orchestration.setup_airgap import *  # noqa: F401, F403
from distill.compute.orchestration.setup_airgap import main  # noqa: F401

if __name__ == "__main__":
    main()
