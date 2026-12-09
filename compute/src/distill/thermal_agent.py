# compatibility shim — module has moved to distill.compute.monitoring.thermal
from distill.compute.monitoring.thermal import *  # noqa: F401, F403
from distill.compute.monitoring.thermal import main  # noqa: F401

if __name__ == "__main__":
    main()
