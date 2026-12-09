# compatibility shim — module has moved to distill.ui.eval.gradio_ui
from distill.ui.eval.gradio_ui import *  # noqa: F401, F403
from distill.ui.eval.gradio_ui import main  # noqa: F401

if __name__ == "__main__":
    main()
