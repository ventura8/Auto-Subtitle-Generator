"""The full-screen text interface: a queue, a run in a child process, its progress and its results.

``gate`` decides whether this terminal can show it, ``launch`` runs it and says when the plain console must take over,
``runner`` runs ``auto_subtitle.py`` as a child, so no model is loaded here and no output changes.
"""
