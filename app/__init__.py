import warnings

# Importing langchain_core runs surface_langchain_deprecation_warnings(), which inserts
# "default" filters at the front of the warning filter list. Install our narrow filter
# afterwards so it takes precedence.
import langchain_core  # noqa: F401

# langgraph-checkpoint (3.0.x) builds a module-level langchain-core Reviver() without an
# explicit allowed_objects, emitting this pending-deprecation notice on import. It is not
# actionable from application code (checkpoints are serialized by langgraph itself) and
# langchain-core is pinned <2 in requirements.txt until langgraph is upgraded.
warnings.filterwarnings(
    "ignore",
    message=r"The default value of `allowed_objects` will change",
    category=PendingDeprecationWarning,
)
