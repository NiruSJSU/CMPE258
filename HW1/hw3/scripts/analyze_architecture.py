import json
import math
from pathlib import Path


def linear_params(in_features, out_features, bias=False):
    return in_features * out_features + (out_features if bias else 0)


def qwen35_text_counts(config):
    text = config["text_config"]
    hidden = text["hidden_size"]
    intermediate = text["intermediate_size"]
    vocab = text["vocab_size"]
    layers = text["layer_types"]
    tied = text.get("tie_word_embeddings", config.get("tie_word_embeddings", False))
    embeddings = vocab * hidden
    lm_head = 0 if tied else vocab * hidden
    mlp_per_layer = 3 * hidden * intermediate
    linear_per_layer = (
        hidden * (2 * text["linear_num_key_heads"] * text["linear_key_head_dim"]
                  + text["linear_num_value_heads"] * text["linear_value_head_dim"])
        + hidden * (text["linear_num_value_heads"] * text["linear_value_head_dim"])
        + 2 * hidden * text["linear_num_value_heads"]
        + (text["linear_conv_kernel_dim"]
           * (2 * text["linear_num_key_heads"] * text["linear_key_head_dim"]
              + text["linear_num_value_heads"] * text["linear_value_head_dim"]))
        + text["linear_num_value_heads"] * text["linear_value_head_dim"] * hidden
    )
    q_heads = text["num_attention_heads"]
    kv_heads = text["num_key_value_heads"]
    head_dim = text["head_dim"]
    full_attention_per_layer = (
        linear_params(hidden, 2 * q_heads * head_dim)
        + linear_params(hidden, kv_heads * head_dim)
        + linear_params(hidden, kv_heads * head_dim)
        + linear_params(hidden, q_heads * head_dim)
    )
    full_count = layers.count("full_attention")
    linear_count = layers.count("linear_attention")
    linear_aux_per_layer = 2 * text["linear_num_value_heads"]
    full_norms = full_count * 2 * head_dim
    linear_norms = linear_count * text["linear_value_head_dim"]
    norms = len(layers) * 2 * hidden + hidden + full_norms + linear_norms
    return {
        "embedding": embeddings,
        "lm_head_extra": lm_head,
        "mlp": len(layers) * mlp_per_layer,
        "linear_attention": linear_count * (linear_per_layer + linear_aux_per_layer),
        "full_attention": full_count * full_attention_per_layer,
        "norms_approx": norms,
        "num_layers": len(layers),
        "linear_layers": linear_count,
        "full_attention_layers": full_count,
        "full_attention_per_layer": full_attention_per_layer,
        "linear_attention_per_layer": linear_per_layer,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "vocab_size": vocab,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "linear_conv_dim": (
            2 * text["linear_num_key_heads"] * text["linear_key_head_dim"]
            + text["linear_num_value_heads"] * text["linear_value_head_dim"]
        ),
        "linear_value_heads": text["linear_num_value_heads"],
        "linear_key_head_dim": text["linear_key_head_dim"],
        "linear_value_head_dim": text["linear_value_head_dim"],
        "conv_kernel_dim": text["linear_conv_kernel_dim"],
    }


def qwen3_full_counts(config):
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    vocab = config["vocab_size"]
    layers = config["num_hidden_layers"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config["head_dim"]
    tied = config.get("tie_word_embeddings", False)
    attention = (
        linear_params(hidden, heads * head_dim)
        + linear_params(hidden, kv_heads * head_dim)
        + linear_params(hidden, kv_heads * head_dim)
        + linear_params(heads * head_dim, hidden)
    )
    mlp = 3 * hidden * intermediate
    norms = layers * (2 * hidden + 2 * head_dim) + hidden
    return {
        "embedding": vocab * hidden,
        "lm_head_extra": 0 if tied else vocab * hidden,
        "mlp": layers * mlp,
        "full_attention": layers * attention,
        "norms_approx": norms,
        "num_layers": layers,
        "attention_per_layer": attention,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "hidden_size": hidden,
        "vocab_size": vocab,
    }


def qwen35_vision_counts(config):
    vision = config["vision_config"]
    hidden = vision["hidden_size"]
    intermediate = vision["intermediate_size"]
    merge_hidden = hidden * vision["spatial_merge_size"] ** 2
    patch_volume = (
        vision["in_channels"]
        * vision["temporal_patch_size"]
        * vision["patch_size"] ** 2
    )
    patch_embed = patch_volume * hidden + hidden
    position_embedding = vision["num_position_embeddings"] * hidden
    attention = (
        hidden * (3 * hidden) + 3 * hidden
        + hidden * hidden + hidden
    )
    mlp = (
        hidden * intermediate + intermediate
        + intermediate * hidden + hidden
    )
    block_norms = 4 * hidden
    merger = (
        2 * hidden
        + merge_hidden * merge_hidden + merge_hidden
        + merge_hidden * vision["out_hidden_size"] + vision["out_hidden_size"]
    )
    return {
        "patch_embed": patch_embed,
        "position_embedding": position_embedding,
        "blocks": vision["depth"] * (attention + mlp + block_norms),
        "merger": merger,
    }


def attention_cache_bytes(layers, kv_heads, head_dim, tokens, bytes_per_value=2):
    return 2 * layers * kv_heads * head_dim * tokens * bytes_per_value


def gib(nbytes):
    return nbytes / (1024 ** 3)


def main():
    root = Path(__file__).resolve().parents[1]
    modern = json.loads((root / "architecture" / "qwen35_2b_config.json").read_text(encoding="utf-8"))
    full = json.loads((root / "architecture" / "qwen3_17b_config.json").read_text(encoding="utf-8"))
    hybrid = qwen35_text_counts(modern)
    vision = qwen35_vision_counts(modern)
    dense = qwen3_full_counts(full)
    text_total = sum(hybrid[k] for k in ("embedding", "mlp", "linear_attention", "full_attention", "norms_approx", "lm_head_extra"))
    vision_total = sum(vision.values())
    print("Qwen3.5-2B text-parameter estimate (includes tied embedding once):")
    for key in ("embedding", "mlp", "linear_attention", "full_attention", "norms_approx", "lm_head_extra"):
        print(f"  {key}: {hybrid[key]:,} ({hybrid[key] / 1e9:.4f}B)")
    print(f"  estimated text total: {text_total:,} ({text_total / 1e9:.4f}B)")
    print("Qwen3.5-2B vision-parameter estimate:")
    for key, value in vision.items():
        print(f"  {key}: {value:,} ({value / 1e9:.4f}B)")
    print(f"  estimated text + vision total: {text_total + vision_total:,} ({(text_total + vision_total) / 1e9:.4f}B)")
    print("Qwen3-1.7B dense text-parameter estimate:")
    for key in ("embedding", "mlp", "full_attention", "norms_approx", "lm_head_extra"):
        print(f"  {key}: {dense[key]:,} ({dense[key] / 1e9:.4f}B)")
    for tokens in (32_768, 262_144):
        hybrid_cache = attention_cache_bytes(hybrid["full_attention_layers"], hybrid["kv_heads"], hybrid["head_dim"], tokens)
        dense_cache = attention_cache_bytes(dense["num_layers"], dense["kv_heads"], dense["head_dim"], tokens)
        print(f"{tokens:,} tokens, bf16/fp16 K+V: hybrid={gib(hybrid_cache):.3f} GiB, dense={gib(dense_cache):.3f} GiB")
    recurrent_elements = (
        hybrid["linear_layers"] * hybrid["linear_value_heads"]
        * hybrid["linear_key_head_dim"] * hybrid["linear_value_head_dim"]
    )
    conv_elements = (
        hybrid["linear_layers"] * (hybrid["conv_kernel_dim"] - 1)
        * hybrid["linear_conv_dim"]
    )
    print(f"Batch-1 fixed linear-attention state: recurrent={recurrent_elements:,} elements "
          f"({recurrent_elements * 4 / 1024**2:.2f} MiB at fp32); "
          f"convolution={conv_elements:,} elements ({conv_elements * 2 / 1024**2:.2f} MiB at bf16/fp16).")


if __name__ == "__main__":
    main()
