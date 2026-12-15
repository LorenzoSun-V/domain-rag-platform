"""Web platform for defectgen (PRD 9.1): web service, database and the model service process.

The web service never imports torch; only webapp.worker does, and only for the real model.
"""
