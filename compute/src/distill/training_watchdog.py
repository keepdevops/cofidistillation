# compatibility shim — module has moved to distill.compute.monitoring.watchdog
from distill.compute.monitoring.watchdog import *  # noqa: F401, F403
from distill.compute.monitoring.watchdog import main  # noqa: F401

if __name__ == "__main__":
    main()
