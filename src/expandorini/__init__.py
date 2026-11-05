"""expandorini — a reproduction harness for LLM query expansion."""

from expandorini.config import LLMConfig, MethodConfig, RetrievalConfig, load_env_file
from expandorini.methods import BaseMethodRunner, ExpansionResult, Query
from expandorini.registry import METHODS, build_method_config, create_method, default_prompt_bank, list_methods
from expandorini.benchmarks import Benchmark, Corpus, Document, EvaluationProtocol

__version__ = "0.1.0"

__all__ = [
    "BaseMethodRunner",
    "Benchmark",
    "Corpus",
    "Document",
    "EvaluationProtocol",
    "ExpansionResult",
    "LLMConfig",
    "METHODS",
    "MethodConfig",
    "Query",
    "RetrievalConfig",
    "__version__",
    "build_method_config",
    "create_method",
    "default_prompt_bank",
    "list_methods",
    "load_env_file",
]
