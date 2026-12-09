# compatibility shim — module has moved to distill.compute.orchestration.airgap
from distill.compute.orchestration.airgap import *  # noqa: F401, F403
from distill.compute.orchestration.airgap import main  # noqa: F401

if __name__ == "__main__":
    main()
