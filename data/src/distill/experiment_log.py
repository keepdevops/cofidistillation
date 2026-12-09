# compatibility shim — module has moved to distill.data.experiments.experiment_log
from distill.data.experiments.experiment_log import *  # noqa: F401, F403
from distill.data.experiments.experiment_log import main  # noqa: F401

if __name__ == "__main__":
    main()
