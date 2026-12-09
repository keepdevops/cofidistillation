# compatibility shim — module has moved to distill.compute.eval.perplexity
from distill.compute.eval.perplexity import *  # noqa: F401, F403
from distill.compute.eval.perplexity import main  # noqa: F401

if __name__ == "__main__":
    main()
