"""Chapter 10 & 11 VFS .safetensors Model Indexer & Single-Page Tensor Loader (FR-1).

Never loads the full model into RAM. Inspects 8-byte .safetensors JSON headers
directly from disk (<50 MB RAM even for 15+ GB models) and slices individual
layer pages on demand via `safetensors.safe_open`.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from huggingface_hub import snapshot_download

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

SAFETENSORS_DTYPE_MAP: Dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


@dataclass
class TensorRef:
    name: str
    shard_file: str
    dtype: str
    shape: List[int]
    data_offsets: List[int]
    byte_size: int
    shard_data_base: int = 0


@dataclass
class VirtualPageSpec:
    page_id: int
    page_type: str              # "EMBED" | "DECODER_LAYER" | "NORM_HEAD"
    layer_index: Optional[int]  # None for EMBED/NORM_HEAD, 0..L-1 for DECODER_LAYER
    label: str
    tensors: List[TensorRef] = field(default_factory=list)
    total_bytes: int = 0
    tied_lm_head_key: Optional[str] = None
    tied_lm_head_shard: Optional[str] = None
    tied_lm_head_bytes: int = 0
    tied_lm_head_dtype: str = "BF16"
    tied_lm_head_shape: List[int] = field(default_factory=list)
    tied_lm_head_offsets: List[int] = field(default_factory=list)
    tied_lm_head_base: int = 0
    sha256_digest: str = ""

    @property
    def size_mb(self) -> float:
        effective_bytes = self.total_bytes + self.tied_lm_head_bytes
        return round(effective_bytes / (1024.0 * 1024.0), 3)


@dataclass
class VFSManifest:
    model_id_or_path: str
    resolved_dir: str
    architecture: str
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int
    tie_word_embeddings: bool
    total_model_bytes: int
    total_pages: int
    pages: List[VirtualPageSpec]

    @property
    def total_model_mb(self) -> float:
        return round(self.total_model_bytes / (1024.0 * 1024.0), 2)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "VFSManifest":
        pages = []
        for p in raw["pages"]:
            t_refs = [TensorRef(**t) for t in p.get("tensors", [])]
            p_copy = dict(p)
            p_copy["tensors"] = t_refs
            pages.append(VirtualPageSpec(**p_copy))
        raw_copy = dict(raw)
        raw_copy["pages"] = pages
        return cls(**raw_copy)


class VFSModelStore:
    """Virtual File System abstraction over single or multi-shard .safetensors."""

    MANIFEST_FILENAME = "vfs_manifest.json"

    def __init__(
        self,
        model_id_or_path: str,
        cache_dir: str | Path = "./model_store",
        compute_sha256: bool = False,
    ) -> None:
        self.model_id_or_path = model_id_or_path
        self.cache_dir = Path(cache_dir)
        self.compute_sha256 = compute_sha256
        self.model_dir: Optional[Path] = None
        self.manifest: Optional[VFSManifest] = None
        self.hf_config_dict: Dict[str, Any] = {}

    def resolve_model_dir(self) -> Path:
        candidate = Path(self.model_id_or_path)
        if candidate.exists() and candidate.is_dir():
            self.model_dir = candidate.resolve()
            return self.model_dir

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        local_dir = snapshot_download(
            repo_id=self.model_id_or_path,
            cache_dir=str(self.cache_dir),
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "tokenizer*",
                "vocab*",
                "merges*",
                "special_tokens*",
                "*.tiktoken",
            ],
        )
        self.model_dir = Path(local_dir).resolve()
        return self.model_dir

    @staticmethod
    def _read_safetensors_header(shard_path: Path) -> Tuple[int, Dict[str, Any]]:
        """Reads ONLY the 8-byte length prefix + JSON header (<1 MB RAM)."""
        with shard_path.open("rb") as fh:
            len_bytes = fh.read(8)
            if len(len_bytes) < 8:
                raise ValueError(f"Corrupt safetensors file: {shard_path}")
            (header_len,) = struct.unpack("<Q", len_bytes)
            header_raw = fh.read(header_len)
        header = json.loads(header_raw.decode("utf-8"))
        return 8 + header_len, header

    @staticmethod
    def _hash_tensor_slice(
        shard_path: Path, data_base_offset: int, start: int, end: int
    ) -> str:
        hasher = hashlib.sha256()
        remaining = end - start
        with shard_path.open("rb") as fh:
            fh.seek(data_base_offset + start)
            while remaining > 0:
                chunk = fh.read(min(4 * 1024 * 1024, remaining))
                if not chunk:
                    break
                hasher.update(chunk)
                remaining -= len(chunk)
        return hasher.hexdigest()

    def build_or_load_manifest(self, manifest_dir: Optional[Path] = None, force_rebuild: bool = False) -> VFSManifest:
        target_dir = Path(manifest_dir) if manifest_dir else self.cache_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        safe_slug = (
            self.model_id_or_path.replace("/", "__").replace("\\", "__").replace(":", "_")
        )
        manifest_path = target_dir / f"{safe_slug}_{self.MANIFEST_FILENAME}"

        # Fast offline path: if manifest already exists and points to a valid local dir, skip Hub check
        if manifest_path.exists() and not force_rebuild:
            with manifest_path.open("r", encoding="utf-8") as fh:
                raw_m = json.load(fh)
            cached_dir = Path(raw_m.get("resolved_dir", ""))
            if cached_dir.exists() and (cached_dir / "config.json").exists():
                loaded = VFSManifest.from_dict(raw_m)
                # Ensure shard_data_base is populated (rebuild once if upgrading manifest schema)
                first_tensors = loaded.pages[0].tensors
                if first_tensors and first_tensors[0].shard_data_base > 0:
                    with (cached_dir / "config.json").open("r", encoding="utf-8") as cfh:
                        self.hf_config_dict = json.load(cfh)
                    self.model_dir = cached_dir
                    self.manifest = loaded
                    return loaded

        model_dir = self.resolve_model_dir()
        cfg_path = model_dir / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing config.json in {model_dir}")
        with cfg_path.open("r", encoding="utf-8") as fh:
            self.hf_config_dict = json.load(fh)

        shards = sorted(model_dir.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

        num_layers = int(self.hf_config_dict["num_hidden_layers"])
        hidden_size = int(self.hf_config_dict["hidden_size"])
        num_heads = int(self.hf_config_dict["num_attention_heads"])
        num_kv_heads = int(self.hf_config_dict.get("num_key_value_heads", num_heads))
        vocab_size = int(self.hf_config_dict["vocab_size"])
        tie_embeddings = bool(self.hf_config_dict.get("tie_word_embeddings", False))
        archs = self.hf_config_dict.get("architectures", ["CausalLM"])
        arch_name = archs[0] if archs else "CausalLM"

        pages: List[VirtualPageSpec] = [
            VirtualPageSpec(
                page_id=0,
                page_type="EMBED",
                layer_index=None,
                label="Page 0: model.embed_tokens",
            )
        ]
        for layer_idx in range(num_layers):
            pages.append(
                VirtualPageSpec(
                    page_id=layer_idx + 1,
                    page_type="DECODER_LAYER",
                    layer_index=layer_idx,
                    label=f"Page {layer_idx + 1}: model.layers.{layer_idx}",
                )
            )
        pages.append(
            VirtualPageSpec(
                page_id=num_layers + 1,
                page_type="NORM_HEAD",
                layer_index=None,
                label=f"Page {num_layers + 1}: model.norm + lm_head",
            )
        )

        total_bytes = 0
        embed_ref: Optional[TensorRef] = None
        has_explicit_lm_head = False
        shard_base_offsets: Dict[str, int] = {}

        for shard in shards:
            base_offset, header = self._read_safetensors_header(shard)
            shard_base_offsets[shard.name] = base_offset
            for key, meta in header.items():
                if key == "__metadata__":
                    continue
                offsets = meta["data_offsets"]
                byte_len = int(offsets[1] - offsets[0])
                total_bytes += byte_len
                tref = TensorRef(
                    name=key,
                    shard_file=shard.name,
                    dtype=meta["dtype"],
                    shape=list(meta["shape"]),
                    data_offsets=list(offsets),
                    byte_size=byte_len,
                    shard_data_base=base_offset,
                )

                if key.startswith("model.embed_tokens."):
                    pages[0].tensors.append(tref)
                    pages[0].total_bytes += byte_len
                    if key == "model.embed_tokens.weight":
                        embed_ref = tref
                elif key.startswith("model.layers."):
                    parts = key.split(".")
                    layer_num = int(parts[2])
                    page_obj = pages[layer_num + 1]
                    page_obj.tensors.append(tref)
                    page_obj.total_bytes += byte_len
                elif key.startswith("model.norm.") or key.startswith("lm_head."):
                    head_page = pages[num_layers + 1]
                    head_page.tensors.append(tref)
                    head_page.total_bytes += byte_len
                    if key == "lm_head.weight":
                        has_explicit_lm_head = True

        # Handle tied word embeddings cleanly when lm_head.weight is omitted from .safetensors
        head_page = pages[num_layers + 1]
        if not has_explicit_lm_head and embed_ref is not None:
            head_page.tied_lm_head_key = embed_ref.name
            head_page.tied_lm_head_shard = embed_ref.shard_file
            head_page.tied_lm_head_bytes = embed_ref.byte_size
            head_page.tied_lm_head_dtype = embed_ref.dtype
            head_page.tied_lm_head_shape = list(embed_ref.shape)
            head_page.tied_lm_head_offsets = list(embed_ref.data_offsets)
            head_page.tied_lm_head_base = embed_ref.shard_data_base

        if self.compute_sha256:
            for p in pages:
                page_hasher = hashlib.sha256()
                for t in sorted(p.tensors, key=lambda x: x.name):
                    shard_path = model_dir / t.shard_file
                    digest = self._hash_tensor_slice(
                        shard_path,
                        shard_base_offsets[t.shard_file],
                        t.data_offsets[0],
                        t.data_offsets[1],
                    )
                    page_hasher.update(f"{t.name}:{digest}".encode("utf-8"))
                p.sha256_digest = page_hasher.hexdigest()[:16]
        else:
            for p in pages:
                meta_sig = "|".join(
                    f"{t.name}:{t.byte_size}" for t in sorted(p.tensors, key=lambda x: x.name)
                )
                p.sha256_digest = hashlib.sha256(meta_sig.encode("utf-8")).hexdigest()[:16]

        manifest = VFSManifest(
            model_id_or_path=self.model_id_or_path,
            resolved_dir=str(model_dir),
            architecture=arch_name,
            num_hidden_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            vocab_size=vocab_size,
            tie_word_embeddings=tie_embeddings,
            total_model_bytes=total_bytes,
            total_pages=len(pages),
            pages=pages,
        )
        with manifest_path.open("w", encoding="utf-8") as fh:
            json.dump(manifest.to_dict(), fh, indent=2)

        self.manifest = manifest
        return manifest

    def load_page_tensors(
        self,
        page_id: int,
        shared_embed_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], int, float]:
        """Slices ONLY `page_id` tensors from disk into CPU RAM.

        Returns:
            (tensor_dict, bytes_read_from_disk, io_latency_ms)
        """
        if self.manifest is None or self.model_dir is None:
            raise RuntimeError("VFSManifest not initialized. Call build_or_load_manifest() first.")

        page = self.manifest.pages[page_id]
        t0 = time.perf_counter()
        tensors: Dict[str, torch.Tensor] = {}
        bytes_read = 0

        # Group tensor keys by shard file so each shard opens at most once per page fault
        by_shard: Dict[str, List[TensorRef]] = {}
        for tref in page.tensors:
            by_shard.setdefault(tref.shard_file, []).append(tref)

        # Read exact byte-ranges via seek+read into private bytearrays (avoids OS mmap RSS bloat!)
        for shard_name, trefs in by_shard.items():
            shard_path = self.model_dir / shard_name
            # Sort by file offset for sequential disk head movement!
            ordered_refs = sorted(trefs, key=lambda r: r.data_offsets[0])
            with shard_path.open("rb") as fh:
                base = ordered_refs[0].shard_data_base
                if base <= 0:
                    base, _ = self._read_safetensors_header(shard_path)
                for tref in ordered_refs:
                    fh.seek(base + tref.data_offsets[0])
                    buf = bytearray(fh.read(tref.byte_size))
                    dt = SAFETENSORS_DTYPE_MAP[tref.dtype]
                    tensors[tref.name] = torch.frombuffer(buf, dtype=dt).view(tref.shape)
                    bytes_read += tref.byte_size

        # Resolve tied lm_head.weight: reuse pinned Page 0 weight if in RAM (0 disk bytes!), else slice from disk
        if page.tied_lm_head_key and "lm_head.weight" not in tensors:
            if shared_embed_weight is not None:
                tensors["lm_head.weight"] = shared_embed_weight
            else:
                shard_path = self.model_dir / str(page.tied_lm_head_shard)
                base = page.tied_lm_head_base
                if base <= 0:
                    base, _ = self._read_safetensors_header(shard_path)
                with shard_path.open("rb") as fh:
                    fh.seek(base + page.tied_lm_head_offsets[0])
                    buf = bytearray(fh.read(page.tied_lm_head_bytes))
                    dt = SAFETENSORS_DTYPE_MAP[page.tied_lm_head_dtype]
                    tensors["lm_head.weight"] = torch.frombuffer(buf, dtype=dt).view(
                        page.tied_lm_head_shape
                    )
                    bytes_read += page.tied_lm_head_bytes

        io_ms = (time.perf_counter() - t0) * 1000.0
        return tensors, bytes_read, io_ms
