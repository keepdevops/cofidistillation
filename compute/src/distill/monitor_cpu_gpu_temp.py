# compatibility shim — module has moved to distill.compute.monitoring.temp_logger
from distill.compute.monitoring.temp_logger import *  # noqa: F401, F403
from distill.compute.monitoring.temp_logger import main  # noqa: F401

if __name__ == "__main__":
    main()
