"""
Configuration management for RAGPile.
"""

from __future__ import annotations

import os
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

import yaml

DEFAULT_CONFIG = {
    "embedding": {
        "default_model": "bge-m3",
        "bge_m3": {
            "model_name": "BAAI/bge-m3",
            "device": "cpu",
            "normalize": True,
            "batch_size": 32,
        },
        "openai": {
            "model": "text-embedding-3-small",
            "api_base": "https://api.openai.com/v1",
            "dimensions": 1536,
        },
        "qwen_vl": {
            "model_name": "Qwen/Qwen2-VL-2B-Instruct",
            "device": "cuda",
            "dtype": "float16",
        },
    },
    "reranker": {
        "default_model": "bge-reranker",
        "bge_reranker": {
            "model_name": "BAAI/bge-reranker-v2-m3",
            "device": "cpu",
            "batch_size": 32,
        },
    },
    "chunking": {
        "default_strategy": "auto",
        "chunk_size": 512,
        "chunk_overlap": 128,
        "min_chunk_size": 50,
        "strategies": {
            "semantic": {
                "threshold": 0.7,
                "min_chunk_size": 128,
                "embedding_model": "bge-m3",
            },
            "hierarchical": {
                "max_depth": 4,
                "include_toc": True,
            },
            "table_aware": {
                "preserve_headers": True,
                "max_table_rows": 100,
                "table_preview_rows": 5,
            },
            "parent_child": {
                "parent_max_tokens": 1500,
                "child_max_tokens": 256,
                "overlap_ratio": 0.2,
            },
            "recursive": {
                "separators": ["\n\n", "\n", ". ", " "],
                "keep_separator": True,
            },
        },
    },
    "storage": {
        "default_vector_store": "faiss",
        "persist_directory": "~/.ragpile/vector_store",
        "faiss": {
            "index_type": "FlatIP",
        },
        "chroma": {
            "persist_directory": "~/.ragpile/chroma",
        },
    },
    "llm": {
        "default_provider": "openai",
        "providers": {
            "openai": {
                "model": "gpt-4o",
                "api_base": "https://api.openai.com/v1",
                "temperature": 0.0,
                "max_tokens": 2048,
            },
            "anthropic": {
                "model": "claude-sonnet-4-20250514",
                "temperature": 0.0,
                "max_tokens": 2048,
            },
        },
    },
    "parser": {
        "use_ocr": True,
        "table_mode": "ACCURATE",  # FAST | ACCURATE
        "max_pages": None,
    },
}


class Config:
    """
    RAGPile configuration manager.
    
    Loads from ~/.ragpile/config.yaml with fallback to defaults.
    Environment variables override config file values.
    """

    _instance: Optional[Config] = None

    def __new__(cls, config_path: Optional[str] = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, config_path: Optional[str] = None):
        if self._initialized:
            return
        self._initialized = True

        self.config_path = Path(config_path) if config_path else self._default_config_path()
        self.config: dict[str, Any] = deepcopy(DEFAULT_CONFIG)
        self._load()

    @staticmethod
    def _default_config_path() -> Path:
        """Get the default config path."""
        xdg_config = os.environ.get("XDG_CONFIG_HOME", "~/.config")
        return Path(xdg_config).expanduser() / "ragpile" / "config.yaml"

    def _load(self) -> None:
        """Load configuration from file, creating if necessary."""
        if self.config_path.exists():
            try:
                with open(self.config_path, "r") as f:
                    user_config = yaml.safe_load(f) or {}
                self._deep_update(self.config, user_config)
            except Exception as e:
                import warnings
                warnings.warn(f"Failed to load config from {self.config_path}: {e}")
        else:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self.save()

    def save(self) -> None:
        """Save current configuration to file."""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.config_path, "w") as f:
            yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)

    def get(self, path: str, default: Any = None) -> Any:
        """
        Get a config value by dot-separated path.
        
        Example: config.get("embedding.bge_m3.model_name")
        """
        keys = path.split(".")
        value = self.config
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
            else:
                return default
            if value is None:
                return default
        return value

    def set(self, path: str, value: Any) -> None:
        """Set a config value by dot-separated path."""
        keys = path.split(".")
        config = self.config
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        config[keys[-1]] = value

    def _deep_update(self, base: dict, update: dict) -> None:
        """Recursively update nested dictionary."""
        for key, value in update.items():
            if isinstance(value, dict) and key in base and isinstance(base[key], dict):
                self._deep_update(base[key], value)
            else:
                base[key] = value

    def reset(self) -> None:
        """Reset to default configuration."""
        self.config = deepcopy(DEFAULT_CONFIG)
        self.save()

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the singleton instance."""
        cls._instance = None


def get_config() -> Config:
    """Get the global config instance."""
    return Config()


# Convenience functions
def get_embedder_config(model: Optional[str] = None) -> dict[str, Any]:
    """Get embedder configuration."""
    cfg = get_config()
    model = model or cfg.get("embedding.default_model", "bge-m3")
    return {
        "model_name": cfg.get(f"embedding.{model}.model_name"),
        "device": cfg.get(f"embedding.{model}.device", "cpu"),
        "batch_size": cfg.get(f"embedding.{model}.batch_size", 32),
        "normalize": cfg.get(f"embedding.{model}.normalize", True),
    }


def get_chunking_config(strategy: str = "auto") -> dict[str, Any]:
    """Get chunking configuration for a strategy."""
    cfg = get_config()
    return {
        "chunk_size": cfg.get("chunking.chunk_size", 512),
        "chunk_overlap": cfg.get("chunking.chunk_overlap", 128),
        "min_chunk_size": cfg.get("chunking.min_chunk_size", 50),
        "strategy_config": cfg.get(f"chunking.strategies.{strategy}", {}),
    }


def get_reranker_config(model: Optional[str] = None) -> dict[str, Any]:
    """Get reranker configuration."""
    cfg = get_config()
    model = model or cfg.get("reranker.default_model", "bge-reranker")
    return {
        "model_name": cfg.get(f"reranker.{model}.model_name"),
        "device": cfg.get(f"reranker.{model}.device", "cpu"),
        "batch_size": cfg.get(f"reranker.{model}.batch_size", 32),
    }


def get_llm_config(provider: Optional[str] = None) -> dict[str, Any]:
    """Get LLM configuration for a provider."""
    cfg = get_config()
    provider = provider or cfg.get("llm.default_provider", "openai")
    return {
        "model": cfg.get(f"llm.providers.{provider}.model"),
        "api_base": cfg.get(f"llm.providers.{provider}.api_base"),
        "temperature": cfg.get(f"llm.providers.{provider}.temperature", 0.0),
        "max_tokens": cfg.get(f"llm.providers.{provider}.max_tokens", 2048),
    }
