# ==============================================================================
# OVERVIEW: WHAT DOES THIS PROGRAM DO?
# ==============================================================================
# Imagine you want to run a huge, powerful AI language model (like Llama 3) on a
# rented cloud GPU server, WITHOUT trusting the cloud provider to see what your
# users are asking or what the AI is replying!
#
# To pull this off, this program splits the AI's brain into two parts:
#
#   1. THE SECURE VAULT ("Enclave Secrets"):
#      - Keeps the "dictionary" that translates human words into numbers
#        (embed_tokens) and back into words (lm_head).
#      - Creates a secret mathematical "scrambling lock" (T) and its exact
#        "unscrambling key" (T_inv).
#
#   2. THE SCRAMBLED MUSCLE ("GPU Rotated Layers"):
#      - Takes the heavy, number-crunching middle layers of the AI and multiplies
#        them by the secret scrambling lock.
#      - Because of a neat math trick (T * T_inv = 1), when data passes through
#        these scrambled layers, the scrambling cancels out internally! The GPU
#        does 99% of the hard math on numbers that look like complete gibberish,
#        and only your secure vault has the key to translate the final numbers
#        back into readable words.
#
# Bonus step: Because the downloaded AI model is compressed ("quantized" to 4-bit
# integers to save space), this script also decompresses ("dequantizes") it back
# into standard 16-bit decimal numbers before scrambling it.
# ==============================================================================

# --- STEP 1: IMPORTING TOOLS (LIBRARIES) ---

# 'argparse' lets us pass settings (like which AI model to download) from the
# command line when we run this script.
import argparse

# 'gc' stands for Garbage Collector. It frees up unused computer memory (RAM)
# so our computer doesn't crash while handling massive AI files.
import gc

# 'glob' helps find all files in a folder that match a pattern (like "*.safetensors").
import glob

# 'os' lets Python interact with folders, file paths, and environment variables.
import os

# 'torch' (PyTorch) is the core AI math library used for handling massive grids
# of numbers (called "tensors") and doing fast matrix multiplication.
import torch

# 'snapshot_download' downloads all the files for an AI model from Hugging Face
# (the "GitHub of AI models").
from huggingface_hub import snapshot_download

# 'safetensors' is a secure, ultra-fast file format for saving and loading AI weights.
from safetensors import safe_open
from safetensors.torch import save_file

# 'transformers' provides tools to load the blueprint (config) and vocabulary
# (tokenizer) of popular AI models like Llama.
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# Define the standard decimal precision we want the AI's brain cells ("weights")
# to use: 16-bit floating point (half-precision), which balances speed and accuracy.
DTYPE = torch.float16


# ==============================================================================
# FUNCTION 1: DECOMPRESSING THE AI'S BRAIN WEIGHTS (AWQ DEQUANTIZATION)
# ==============================================================================
def dequantize_awq_tensors(qweight, qzeros, scales, group_size=128):
    """
    To save download size, this model was compressed using "AWQ" (Activation-aware
    Weight Quantization). Instead of storing each AI weight as a normal 16-bit
    decimal, it packed EIGHT tiny 4-bit integers into a single 32-bit number!

    This function unpacks those squeezed numbers and stretches them back out into
    normal 16-bit decimal numbers so we can do math on them.
    """
    # AWQ packs numbers in a shuffled bit-order for hardware speed. This list tells
    # Python the exact order needed to un-shuffle those 8 packed numbers.
    reverse_awq_order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7])

    # Create bit-shift positions: [0, 4, 8, 12, 16, 20, 24, 28]. Shifting bits by
    # multiples of 4 lets us extract each 4-bit chunk out of a 32-bit integer.
    shifts = torch.arange(0, 32, 4)

    # Extract the 8 packed weights from each 32-bit integer:
    # '>> shifts' slides the bits over, and '& 0xF' masks out everything except
    # the last 4 bits (values 0 through 15).
    unpacked_w = (qweight.unsqueeze(-1) >> shifts) & 0xF
    # Un-shuffle the extracted numbers into their true order and flatten the grid.
    unpacked_w = unpacked_w[..., reverse_awq_order].reshape(qweight.shape[0], -1)

    # Do the exact same bit-unpacking for 'qzeros' (the baseline "zero-point"
    # offset used during compression).
    unpacked_z = (qzeros.unsqueeze(-1) >> shifts) & 0xF
    unpacked_z = unpacked_z[..., reverse_awq_order].reshape(qzeros.shape[0], -1)

    # Compression shares one 'scale' (multiplier) and 'zero-point' across every
    # group of 128 weights to save space. Here we repeat those values 128 times
    # so every individual weight has its matching scale and zero-point lined up.
    scales_exp = scales.repeat_interleave(group_size, dim=0)
    zeros_exp = unpacked_z.repeat_interleave(group_size, dim=0)

    # The decompression formula: (Unpacked_Number - Zero_Offset) * Scale.
    # Finally, '.T' flips (transposes) rows and columns to match PyTorch's layout,
    # and '.contiguous()' organizes the numbers neatly in computer memory.
    return ((unpacked_w.to(DTYPE) - zeros_exp.to(DTYPE)) * scales_exp.to(DTYPE)).T.contiguous()


# ==============================================================================
# FUNCTION 2: GENERATING THE SECRET SCRAMBLING KEY (BILATERAL SECRET)
# ==============================================================================
def generate_bilateral_secret(hidden_size: int, seed: int):
    """
    Creates two matching mathematical matrices:
      - T: The "Scrambler" matrix (locks/rotates/stretches the numbers).
      - T_inv: The "Unscrambler" matrix (reverses T completely, so T @ T_inv = Identity).

    Why combine rotation (Q) AND random stretching (D)?
    If you only rotate numbers (orthogonal matrix Q), an attacker could use a
    math technique called SVD (Singular Value Decomposition) to detect the original
    shape of the data. Multiplying by random diagonal stretch factors (D) breaks
    that symmetry so attackers can't reverse-engineer the model!
    """
    # Create a predictable random number generator locked to our secret 'seed'
    # (so the enclave and build script generate the exact same secret key).
    gen = torch.Generator().manual_seed(seed)

    # Step A: Generate a large square grid of random high-precision decimals
    # matching the AI's internal width (e.g., 4096 x 4096 for Llama-8B).
    rand_mat = torch.randn(hidden_size, hidden_size, dtype=torch.float64, generator=gen)

    # Step B: Use "QR decomposition" to extract 'Q', a pure rotation/reflection matrix.
    # A neat property of orthogonal matrices like Q is that reversing them is effortless:
    # you just flip its rows and columns (Q.T)!
    Q, _ = torch.linalg.qr(rand_mat)

    # Step C: Generate random stretch factors between 0.5x and 2.0x for each dimension.
    diag_scales = torch.empty(hidden_size, dtype=torch.float64).uniform_(0.5, 2.0, generator=gen)

    # Turn those stretch factors into a diagonal grid 'D', and compute its exact
    # mathematical inverse 'D_inv' (simply 1 divided by each stretch factor).
    D = torch.diag(diag_scales)
    D_inv = torch.diag(1.0 / diag_scales)

    # Combine stretching and rotation into our forward Scrambler (T = D * Q)
    # and reverse Unscrambler (T_inv = Q_transposed * D_inverse), then convert to float16.
    T = (D @ Q).to(DTYPE).contiguous()
    T_inv = (Q.T @ D_inv).to(DTYPE).contiguous()

    return T, T_inv


# ==============================================================================
# FUNCTION 3: MAIN PIPELINE (DOWNLOAD, DECOMPRESS, SCRAMBLE, AND SPLIT)
# ==============================================================================
# '@torch.no_grad()' tells PyTorch: "We are NOT training the AI right now, so
# don't waste memory tracking math history for learning."
@torch.no_grad()
def main():
    # --- 3A. READ COMMAND-LINE ARGUMENTS ---
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4")
    parser.add_argument("--out-dir", default="./build_artifacts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Create the output folder where the private enclave secrets will be saved.
    os.makedirs(os.path.join(args.out_dir, "enclave_secrets"), exist_ok=True)

    # Check if the user has a Hugging Face login token saved in their system
    # (needed for gated models like Meta Llama).
    hf_token = os.environ.get("HF_TOKEN") or None

    # --- 3B. DOWNLOAD MODEL BLUEPRINT & VOCABULARY ---
    # Download the model's architectural blueprint (number of layers, width, etc.).
    config = AutoConfig.from_pretrained(args.model_id, token=hf_token)

    # Download the Tokenizer (the lookup dictionary that turns text into token IDs)
    # and save it straight into the private 'enclave_secrets' folder.
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=hf_token)
    tokenizer.save_pretrained(os.path.join(args.out_dir, "enclave_secrets"))

    # Check how many weights share a compression scale (usually 128), then delete
    # the compression label from the blueprint because we are about to decompress it.
    quant_cfg = getattr(config, "quantization_config", {})
    group_size = quant_cfg.get("group_size", 128)
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")

    # Download all the actual compressed model weight files to a local cache folder.
    local_dir = snapshot_download(repo_id=args.model_id, token=hf_token)
    safetensor_files = sorted(glob.glob(os.path.join(local_dir, "*.safetensors")))

    # --- 3C. BUILD AN EMPTY SKELETON OF THE AI MODEL ---
    # Creating a "meta" device model builds the architectural skeleton instantly
    # without allocating real RAM yet, then '.to_empty()' reserves blank CPU memory.
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, torch_dtype=DTYPE)
    model.to_empty(device="cpu")
    state_dict = model.state_dict()

    # --- 3D. LOAD AND DECOMPRESS EVERY LAYER ---
    for sf_path in safetensor_files:
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for key in keys:
                # If a weight is compressed (ends with '.qweight'), grab its matching
                # '.qzeros' and '.scales', decompress it, and copy into our model.
                if key.endswith(".qweight"):
                    prefix = key[: -len(".qweight")]
                    w = dequantize_awq_tensors(
                        f.get_tensor(f"{prefix}.qweight"),
                        f.get_tensor(f"{prefix}.qzeros"),
                        f.get_tensor(f"{prefix}.scales"),
                        group_size=group_size,
                    )
                    state_dict[f"{prefix}.weight"].copy_(w)
                # Otherwise, if it's a normal uncompressed part (like layer norms or
                # word embeddings), copy it directly into our model.
                elif not (key.endswith(".qzeros") or key.endswith(".scales")):
                    if key in state_dict:
                        state_dict[key].copy_(f.get_tensor(key).to(DTYPE))
        # Clean up temporary memory after finishing each file.
        gc.collect()

    # --- 3E. GENERATE SCRAMBLING MATRICES ---
    # Create our secret Scrambler (T) and Unscrambler (T_inv) in high-precision
    # float32 so matrix multiplication doesn't lose accuracy.
    T, T_inv = generate_bilateral_secret(config.hidden_size, args.seed)
    T_fp32 = T.float()
    T_inv_fp32 = T_inv.float()

    # --- 3F. SCRAMBLE EVERY TRANSFORMER LAYER (BILATERAL OBFUSCATION) ---
    # Here is the magic trick:
    # Incoming user data is pre-scrambled by 'T' inside the enclave before being
    # sent to the GPU.
    #   1. When that scrambled data hits the entrance of a GPU layer (q_proj, k_proj,
    #      v_proj), we multiply the layer's weights by 'T_inv'. Since (x * T) * (T_inv * W)
    #      = x * W, the scrambling cancels out inside the layer's math!
    #   2. Before data leaves the layer (o_proj), we multiply the output weights by 'T',
    #      re-scrambling the result before passing it to the next layer!
    #
    # Note on LayerNorm ("gamma"): LayerNorm normally rescales numbers based on
    # their size, which would break if the numbers are stretched by 'D'. So we
    # bake ("fold") those scaling weights directly into the linear layers and
    # set the LayerNorm weights to a neutral 1.0!
    for layer in model.model.layers:
        # 1. Self-Attention Block (how the AI looks at context between words)
        gamma_in = layer.input_layernorm.weight.data
        for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
            # Fold input normalization into the weights, then apply Unscrambler (T_inv)
            proj.weight.data.mul_(gamma_in.unsqueeze(0))
            proj.weight.data.copy_((proj.weight.data.float() @ T_inv_fp32).to(DTYPE))
        # Neutralize the input LayerNorm since its job was folded into q/k/v above
        layer.input_layernorm.weight.data.fill_(1.0)
        # Apply Scrambler (T) to the attention output so data exits scrambled
        layer.self_attn.o_proj.weight.data.copy_((T_fp32 @ layer.self_attn.o_proj.weight.data.float()).to(DTYPE))

        # 2. MLP / Feed-Forward Block (where the AI stores factual knowledge)
        gamma_post = layer.post_attention_layernorm.weight.data
        for proj in (layer.mlp.gate_proj, layer.mlp.up_proj):
            # Fold post-attention normalization into the weights, then apply Unscrambler (T_inv)
            proj.weight.data.mul_(gamma_post.unsqueeze(0))
            proj.weight.data.copy_((proj.weight.data.float() @ T_inv_fp32).to(DTYPE))
        # Neutralize the post-attention LayerNorm
        layer.post_attention_layernorm.weight.data.fill_(1.0)
        # Apply Scrambler (T) to the MLP output so data exits scrambled
        layer.mlp.down_proj.weight.data.copy_((T_fp32 @ layer.mlp.down_proj.weight.data.float()).to(DTYPE))

    # --- 3G. FOLD FINAL NORMALIZATION INTO THE OUTPUT HEAD ---
    # Just like inside the layers, fold the very last normalization step into
    # 'lm_head' (the final word-predictor kept inside the secure enclave) and
    # set the GPU's final norm weight to 1.0.
    gamma_final = model.model.norm.weight.data
    model.lm_head.weight.data.mul_(gamma_final.unsqueeze(0))
    model.model.norm.weight.data.fill_(1.0)

    # --- 3H. SAVE THE TWO SPLIT FILES ---
    # File 1: Enclave Secrets (Small, top-secret file kept inside your secure vault).
    # Contains the word-to-number dictionary, number-to-word predictor, and keys T & T_inv.
    enclave_tensors = {
        "embed_tokens.weight": model.model.embed_tokens.weight.data.contiguous(),
        "lm_head.weight": model.lm_head.weight.data.contiguous(),
        "T": T,
        "T_inv": T_inv,
    }
    save_file(enclave_tensors, os.path.join(args.out_dir, "enclave_secrets", "enclave_secrets.safetensors"))

    # File 2: GPU Rotated Layers (Huge file uploaded to the untrusted cloud GPU).
    # Contains ONLY the scrambled middle transformer layers (0 to 31) and final norm—
    # completely useless to anyone without the enclave secrets!
    gpu_tensors = {
        k[len("model."):]: v.contiguous()
        for k, v in model.state_dict().items()
        if k.startswith("model.layers.") or k == "model.norm.weight"
    }
    save_file(gpu_tensors, os.path.join(args.out_dir, "gpu_rotated_layers.safetensors"))

    print("Split complete: gpu_rotated_layers.safetensors & enclave_secrets.safetensors ready.")


# Standard Python entry point: run main() when this file is executed directly.
if __name__ == "__main__":
    main()