"""The optional local AI pass (off by default).

Nothing outside this package imports it unless the user turns the AI pass on, so a normal
conversion never starts a model. See docs/architecture.md, "Optional AI pass".

- :mod:`tomecast.ai.judge`: judgment calls on numbered lines (keep, drop, chapter start). The
  model only names line numbers; the app makes the edits and checks that no kept line changed.
- :mod:`tomecast.ai.llama`: runs ``llama-server`` (llama.cpp) behind a small interface.
- :mod:`tomecast.ai.cleanup_pass`: the pass as the window and ``--ai-cleanup`` run it: the
  consent and download, the server, the judge, and a note instead of an error.

The pinned llama.cpp build and model files are in :mod:`tomecast.manifest`
(``AI_CLEANUP_ASSETS``).
"""
