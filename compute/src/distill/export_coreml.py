# compatibility shim — module has moved to distill.compute.export.coreml
from distill.compute.export.coreml import *  # noqa: F401, F403
from distill.compute.export.coreml import main  # noqa: F401

if __name__ == "__main__":
    main()
