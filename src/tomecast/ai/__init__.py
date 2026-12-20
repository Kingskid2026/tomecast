"""The optional local AI pass (off by default).

Nothing outside this package imports it unless the user turns the AI pass on, so a normal
conversion never starts a model. See docs/architecture.md, "Optional AI pass".

- :mod:`tomecast.ai.judge`: judgment calls on numbered lines (keep, drop, chapter start). The
  model only names line numbers; the app makes the edits and checks that no kept line changed.
- :mod:`tomecast.ai.llama`: the judge's model in ``llama-server`` (llama.cpp), on the runner
  the AI add-ons share (:mod:`tomecast.engines.llamacpp`).
- :mod:`tomecast.ai.cleanup_pass`: the pass as the window and ``--ai-cleanup`` run it: the
  consent and download, the graphics card or the CPU, the judge, and a note instead of an
  error.

The pinned llama.cpp builds and model file are in :mod:`tomecast.manifest`
(``LLAMACPP_ASSETS``, ``LFM3_QAD_Q4_0``).
"""
