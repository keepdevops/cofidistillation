# compatibility shim — module has moved to distill.compute.orchestration.expert
from distill.compute.orchestration.expert import *  # noqa: F401, F403
from distill.compute.orchestration.expert import DEFAULT_SYSTEM_PROMPT  # noqa: F401
from distill.compute.orchestration.expert import DOMAIN_SYSTEM_PROMPTS  # noqa: F401
from distill.compute.orchestration.expert import main  # noqa: F401

if __name__ == "__main__":
    main()
