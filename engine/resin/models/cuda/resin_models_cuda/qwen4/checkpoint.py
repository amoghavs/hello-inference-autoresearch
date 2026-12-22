"""Stream Qwen4 (qwen4_moe) FP8 checkpoints into the Resin model.

BF16 tensors load as-is. Routed experts (FP8 E4M3, block-128 ``weight_scale_inv``)
stack into ``w13 [E, 2I, H]`` (gate rows then up rows) and ``w2 [E, H, I]`` without
any requantization. The PLE n-gram table (FP8 shards + ``weight_scale``) is kept in
FP8 on the GPU and dequantized per looked-up row. Every checkpoint tensor in the
text model's scope must land somewhere; ``mtp.*`` is in scope only with
``include_mtp`` (the speculative drafter); vision tensors are out of scope.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import torch

from resin.backend.loading import MODEL_FILES, assign_model_tensor, read_config, resolve_hub_model
from resin.backend.safetensors import SafetensorReader, indexed_tensor_files
from resin.backend.torch import use_default_dtype
from resin_models_cuda.qwen4.config import Qwen4Config
from resin_models_cuda.qwen4.model import Qwen4ForCausalLM, layer_multipliers, ngram_head_sizes
from resin_models_cuda.qwen4.ple_uva import PLE_CPU_OFFLOAD_ENV, ple_cpu_offload

_LOG = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
TOKENIZER_FILES = (
    "tokenizer_config.json",
    "tiktoken.model",
    "generation_config.json",
    "chat_template.jinja",
)

_EXPERT = re.compile(
    r"^(model\.language_model|mtp)\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)


def _check_mtp(text: dict[str, Any], config: Qwen4Config) -> None:
    """The bundled predictor must be the one layer ``Qwen4MTP`` implements."""
    mtp = text.get("mtp")
    if text.get("mtp_num_hidden_layers") != 1 or not isinstance(mtp, dict):
        raise ValueError("Qwen4 MTP drafting needs exactly one bundled MTP layer")
    if list(mtp.get("layer_types") or ()) != ["full_attention"]:
        raise ValueError(f"unsupported Qwen4 MTP layer types {mtp.get('layer_types')!r}")
    if "rope_theta" in mtp and float(mtp["rope_theta"]) != config.rope_theta:
        raise ValueError("Qwen4 MTP rope_theta differs from the target's")
    if text.get("mtp_use_dedicated_embeddings"):
        raise ValueError("Qwen4 MTP with dedicated embeddings is not supported")


_NGRAM = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\."
    r"(ngram_embedding\.shard_(\d+)\.weight|ngram_embedding\.weight_scale|"
    r"layer_multipliers|ngram_heads_offsets|ngram_heads_vocab_sizes)$"
)


def resolve_model_path(model: str | Path, revision: str | None = None) -> Path:
    return resolve_hub_model(
        model,
        revision,
        default=(DEFAULT_MODEL, DEFAULT_REVISION),
        files=(*MODEL_FILES, *TOKENIZER_FILES),
    )


def _check_quantization(raw: dict[str, Any]) -> None:
    quantization = raw.get("quantization_config")
    if not isinstance(quantization, dict):
        raise ValueError("Qwen4 FP8 checkpoint has no quantization_config")
    if quantization.get("quant_method") != "fp8":
        raise ValueError(f"unsupported Qwen4 quant_method {quantization.get('quant_method')!r}")
    if list(quantization.get("weight_block_size") or ()) != [128, 128]:
        raise ValueError("Qwen4 FP8 experts must use 128x128 weight blocks")
    if quantization.get("activation_scheme") != "dynamic":
        raise ValueError("Qwen4 FP8 experts must use dynamic activation scales")


def _scale_grouping(scale: torch.Tensor, rows: int, shard_rows: list[int]) -> tuple[torch.Tensor, int]:
    """(FP32 scales, rows per scale) for the n-gram table's ``weight_scale``."""
    flat = scale.float().reshape(-1)
    if flat.numel() == 1:
        return flat, rows
    if tuple(scale.shape) in {(rows,), (rows, 1)}:
        return flat, 1
    blocks = -(-rows // 128)
    if tuple(scale.shape) in {(blocks,), (blocks, 1)}:
        return flat, 128
    if flat.numel() == len(shard_rows) and len(set(shard_rows)) == 1:
        return flat, shard_rows[0]
    raise ValueError(
        f"unsupported n-gram weight_scale shape {tuple(scale.shape)} for {rows} rows "
        f"in {len(shard_rows)} shards"
    )


def load_model(
    model_path: str | Path,
    *,
    device: str | torch.device,
    include_mtp: bool = False,
    ple_offload: bool | None = None,
) -> tuple[Qwen4ForCausalLM, Qwen4Config, dict[str, Any]]:
    root = Path(model_path).expanduser().resolve()
    raw = read_config(root)
    _check_quantization(raw)
    config = Qwen4Config.from_hugging_face(raw)
    if include_mtp:
        _check_mtp(raw["text_config"], config)
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("the Qwen4 CUDA runner loads weights on CUDA only")
    offload_ple = ple_cpu_offload() if ple_offload is None else bool(ple_offload)
    with use_default_dtype(torch.bfloat16), torch.device("meta"):
        model = Qwen4ForCausalLM(config, include_mtp=include_mtp)
    dense = set(model.state_dict())
    language = model.language_model
    # Hash buffers were built under the meta device: rebuild them for real.
    for index, layer_id in enumerate(config.ple_layers):
        embedding = language.layers[layer_id].ple.ple_embedding
        sizes, offsets = ngram_head_sizes(config, index)
        multipliers = layer_multipliers(config.vocab_size, config.ngram_size, index, config.seed)
        embedding.multipliers = torch.tensor(multipliers, dtype=torch.long, device=target)
        embedding.head_sizes = torch.tensor(sizes, dtype=torch.long, device=target)
        embedding.head_offsets = torch.tensor(offsets, dtype=torch.long, device=target)
        embedding.row_scales = torch.empty(
            0, dtype=torch.float32, device="cpu" if offload_ple else target
        )

    tensor_files = indexed_tensor_files(root, require_index=True)
    scope = {
        key: path
        for key, path in tensor_files.items()
        if key.startswith("model.language_model.")
        or key.startswith("lm_head.")
        or (include_mtp and key.startswith("mtp."))
    }
    # Allocate the stacked expert storage once per layer.
    experts, intermediate = config.num_experts, config.moe_intermediate_size
    hidden = config.hidden_size
    expert_layers = {"model.language_model": list(language.layers)}
    if model.mtp is not None:
        expert_layers["mtp"] = list(model.mtp.layers)
    for layer in (layer for layers in expert_layers.values() for layer in layers):
        stack = layer.mlp.experts
        stack.w13 = torch.empty(experts, 2 * intermediate, hidden, dtype=torch.float8_e4m3fn, device=target)
        stack.w13_scale = torch.empty(experts, 2 * intermediate // 128, hidden // 128, dtype=torch.float32, device=target)
        stack.w2 = torch.empty(experts, hidden, intermediate, dtype=torch.float8_e4m3fn, device=target)
        stack.w2_scale = torch.empty(experts, hidden // 128, intermediate // 128, dtype=torch.float32, device=target)
    expert_seen: set[tuple[str, int, int, str, str]] = set()
    ngram: dict[int, dict[str, Any]] = {}
    unexpected: list[str] = []

    with SafetensorReader() as reader:
        for key, path in sorted(scope.items(), key=lambda item: (str(item[1]), item[0])):
            if key in dense:
                assign_model_tensor(model, key, reader.read(path, key), device=target)
                dense.discard(key)
                continue
            if match := _EXPERT.match(key):
                owner, layer_id, expert = match[1], int(match[2]), int(match[3])
                projection, kind = match[4], match[5]
                layers = expert_layers.get(owner, [])
                if not (0 <= layer_id < len(layers) and 0 <= expert < experts):
                    unexpected.append(key)
                    continue
                stack = layers[layer_id].mlp.experts
                tensor = reader.read(path, key)
                if projection == "down_proj":
                    destination = stack.w2 if kind == "weight" else stack.w2_scale
                    destination[expert].copy_(tensor)
                else:
                    store = stack.w13 if kind == "weight" else stack.w13_scale
                    half = store.shape[1] // 2
                    rows = slice(0, half) if projection == "gate_proj" else slice(half, 2 * half)
                    if tuple(tensor.shape) != tuple(store[expert, rows].shape):
                        raise ValueError(f"shape mismatch for {key!r}: {tuple(tensor.shape)}")
                    store[expert, rows].copy_(tensor)
                if projection == "down_proj" and tuple(tensor.shape) != tuple(destination[expert].shape):
                    raise ValueError(f"shape mismatch for {key!r}: {tuple(tensor.shape)}")
                expert_seen.add((owner, layer_id, expert, projection, kind))
                continue
            if match := _NGRAM.match(key):
                entry = ngram.setdefault(int(match[1]), {"shards": {}})
                tensor = reader.read(path, key)
                if match[3] is not None:
                    entry["shards"][int(match[3])] = tensor if offload_ple else tensor.to(target)
                else:
                    entry[match[2].rsplit(".", 1)[-1]] = tensor
                continue
            unexpected.append(key)
    if unexpected:
        raise ValueError(f"checkpoint has unexpected tensors: {sorted(unexpected)[:8]}")
    if dense:
        raise ValueError(f"checkpoint is missing tensors: {sorted(dense)[:8]}")
    wanted = sum(len(layers) for layers in expert_layers.values()) * experts * 6
    if len(expert_seen) != wanted:
        raise ValueError(f"checkpoint has {len(expert_seen)} of {wanted} routed expert tensors")

    ple_layers = {layer for layer in range(config.num_hidden_layers) if language.layers[layer].ple is not None}
    if set(ngram) != ple_layers:
        raise ValueError(f"n-gram tables for layers {sorted(ngram)}, PLE layers {sorted(ple_layers)}")
    for layer_id, entry in ngram.items():
        embedding = language.layers[layer_id].ple.ple_embedding
        for name, expected in (
            ("layer_multipliers", embedding.multipliers),
            ("ngram_heads_vocab_sizes", embedding.head_sizes),
            ("ngram_heads_offsets", embedding.head_offsets),
        ):
            if name not in entry:
                raise ValueError(f"layer {layer_id} n-gram {name} is missing")
            if not torch.equal(entry[name].long().reshape(-1), expected.cpu()):
                raise ValueError(f"layer {layer_id} n-gram {name} disagrees with the hash spec")
        shards = entry["shards"]
        if sorted(shards) != list(range(len(shards))) or not shards:
            raise ValueError(f"layer {layer_id} n-gram shards are not contiguous")
        num_shards = len(shards)
        shard_rows = [shards[index].shape[0] for index in range(num_shards)]
        rows = sum(shard_rows)
        first_shard = shards[0]
        if rows not in {embedding.total_rows, embedding.padded_rows}:
            raise ValueError(f"layer {layer_id} n-gram table has {rows} rows")
        if first_shard.ndim != 2 or first_shard.shape[1] != embedding.head_dim:
            raise ValueError(f"layer {layer_id} n-gram row width {first_shard.shape[1]}")
        dtype = first_shard.dtype
        if dtype not in {torch.float8_e4m3fn, torch.bfloat16}:
            raise ValueError(f"unsupported n-gram table dtype {dtype}")
        if offload_ple:
            # Allocate one contiguous pinned host buffer directly and release shards as we copy.
            table = torch.empty((rows, embedding.head_dim), dtype=dtype, pin_memory=True)
            cursor = 0
            for index in range(num_shards):
                part = shards.pop(index)
                if part.dtype != dtype or part.ndim != 2 or part.shape[1] != embedding.head_dim:
                    raise ValueError(
                        f"layer {layer_id} n-gram shard {index} shape/dtype mismatch: "
                        f"{tuple(part.shape)} {part.dtype}"
                    )
                end = cursor + part.shape[0]
                table[cursor:end].copy_(part)
                cursor = end
                del part
        else:
            parts = [shards[index] for index in range(num_shards)]
            table = torch.cat(parts) if len(parts) > 1 else parts[0]
            del parts
        if dtype == torch.float8_e4m3fn:
            if "weight_scale" not in entry:
                raise ValueError(f"layer {layer_id} FP8 n-gram table has no weight_scale")
            scales, per = _scale_grouping(entry["weight_scale"], rows, shard_rows)
            embedding.row_scales = (
                scales.contiguous().pin_memory() if offload_ple else scales.to(target)
            )
            embedding.rows_per_scale = per
        else:
            if "weight_scale" in entry:
                raise ValueError(f"layer {layer_id} BF16 n-gram table has a weight_scale")
        embedding.table = table
        if offload_ple:
            _LOG.info(
                "qwen4 PLE layer %d n-gram table pinned in CPU RAM for UVA lookup "
                "(shape=%s, dtype=%s, %.2f GiB, scales=%s pinned=%s)",
                layer_id,
                tuple(table.shape),
                table.dtype,
                table.numel() * table.element_size() / 2**30,
                tuple(embedding.row_scales.shape),
                embedding.row_scales.is_pinned() if embedding.row_scales.numel() else False,
            )
        del shards

    language.materialize_buffers(target)
    if model.mtp is not None:
        model.mtp.share_decode_counters(language)
    for name, tensor in (*model.named_parameters(), *model.named_buffers()):
        if tensor.is_meta:
            raise ValueError(f"{name!r} was not loaded or materialized")
    language.fuse_hyper_projections()
    if model.mtp is not None:
        model.mtp.fuse_hyper_projections()
    # Fusing copies each GDN block's four input projections into one tensor (1.5 GB over 30 layers); return the
    # originals' freed segments to the driver so the cache sizing (mem_get_info) does not count them as used.
    torch.cuda.empty_cache()
    model.eval()
    return model, config, raw


__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_REVISION",
    "PLE_CPU_OFFLOAD_ENV",
    "load_model",
    "ple_cpu_offload",
    "resolve_model_path",
]
