# compatibility shim — module has moved to distill.compute.orchestration.agent
from distill.compute.orchestration.agent import *  # noqa: F401, F403
from distill.compute.orchestration.agent import main  # noqa: F401

if __name__ == "__main__":
    main()
