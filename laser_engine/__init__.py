"""Where experiments run: Google Colab, driven through the Colab MCP server.

The pipeline code (laser/ methods, rewards, evals) is unchanged. This package only wraps it:

    credentials.py   the Hugging Face token, in credentials.json in the project folder (git-ignored)
    notebook.py      the cells of a run, generated from the experiment: a plan, setup (GPU, dependencies, tokens, `pip install` of the
                     laser package from the git repo, the experiment folder), one cell per phase (evaluate base, train a stage,
                     evaluate a stage), the results download; also usable as a plain .ipynb
    session.py       runs those cells in your Colab notebook through the Colab MCP server, tracks progress and
                     errors, and copies the results into training_runs/<experiment>/<run_id>/ on this machine
    colab.py         start() for the app and CLI, write_notebook() for running by hand
"""
