# CipherWeave

## **Privacy-preserving LLM hosting through secret weight transformations, attested enclaves and proprietary fine-tuning.**
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

CipherWeave is a research architecture for running large language models (LLMs) on cloud GPUs while reducing the exposure of private prompts, responses and proprietary model parameters to the cloud host. It combines conventional encryption, hardware-isolated execution and mathematical obfuscation rather than requiring every calculation to run inside an expensive confidential GPU.

**Research publication title:** *Towards Confidential LLM Inference on Untrusted GPUs via Secret Weight Transformations, Attested Enclaves and Proprietary Fine-Tuning*

## Concept visualization

![CipherWeave concept visualization — private model preparation, attested deployment and split GPU inference](docs/concept_visualization.png)

> **Reading the diagram:** The confidentiality claims in the illustration represent the design objective. The GPU-side transformations are not proven encryption, and resistance to reconstruction of private text remains a research question.

## 1. The problem CipherWeave addresses

- An LLM turns text into numbers, performs billions of mathematical operations and converts the results back into text.
- Ordinary cloud hosting may expose these numbers, model weights and conversation history to a compromised host with sufficient privileges, even when network traffic and disks are encrypted.
- A GPU is excellent at large matrix calculations, but an ordinary GPU does not necessarily provide a confidential execution boundary.
- CipherWeave aims to retain GPU acceleration while keeping the most sensitive assets and operations within a hardware-isolated trusted environment.

**Analogy:** Imagine a private office with a powerful calculator outside it. The office keeps the original documents, secret instructions and final decisions inside, and sends numerical tasks to the calculator. The challenge is ensuring that the calculator's observations do not reveal the documents.

## 2. Build a proprietary model on-premises

- **Base model:** Start with a pretrained LLM, such as a Llama 3 family model. Think of it as an employee who already has general knowledge.
- **Private dataset:** Use your own domain-specific examples to teach the model about your organisation's tasks and terminology.
- **QLoRA:** Fine-tune a quantized base model using small trainable adapters, reducing the memory needed for training. Think of these adapters as a specialised training manual rather than rewriting an entire textbook.
- **Adapter merging:** Merge the learned adapter updates into the base weights, using a compatible precision and model representation. The resulting weights are specific to your trained model.
- **Private ownership:** Keep the untransformed fine-tuned checkpoint and training data under your control. Public base weights may still be known to an adversary.

**Why it matters:** Proprietary weights introduce uncertainty for an observer who knows only the public base model. Fine-tuning is not encryption, however, and does not establish that the model or its training data cannot be recovered or inferred.

## 3. Transform the model weights using a secret matrix

- Generate a secret invertible transformation matrix `T` and its inverse `T⁻¹` on-premises. An orthogonal transformation is particularly useful because it preserves vector lengths.
- Transform the GPU-side weights to operate with the transformed hidden representations.
- Keep the secret matrices inside the trusted enclave during inference; do not intentionally provision them to the host GPU.
- Split the model into an enclave asset package and a GPU-side transformed weight package.

**Analogy:** Imagine rotating a map using a secret angle and adjusting a ruler to work in the rotated coordinate system. The calculator can still perform useful measurements without being handed the original map orientation.

### A small numerical example

Using row vectors, let the original input be `x = [3, 4]` and the original weight column be `W = [2, 1]ᵀ`.

```text
T = [ 0  1 ]       T⁻¹ = [ 0 -1 ]
    [-1  0 ]             [ 1  0 ]

Original calculation:     xW = 3×2 + 4×1 = 10
Transformed input:        xT = [-4, 3]
Transformed weight:       T⁻¹W = [-1, 2]ᵀ
GPU calculation:          (-4)×(-1) + 3×2 = 10
```

The algebra is `(xT)(T⁻¹W) = xW`. The result is preserved in exact arithmetic; finite-precision implementations may introduce rounding differences.

**Why it matters:** The GPU can perform compatible linear operations without directly receiving the original hidden vector or original weight matrix. This is a change of mathematical coordinates, not cryptographic encryption. In this example the result itself is ordinary, not scrambled. Nonlinear operations and residual connections require separately designed transformations.

## 4. Encrypt the enclave assets before cloud deployment

- Package the secret matrices, tokenizer, embeddings, output head and other enclave-required model assets on-premises.
- Protect the package using Hybrid Public Key Encryption (HPKE), or use HPKE to protect a data-encryption key that encrypts a large package with authenticated symmetric encryption.
- Upload the encrypted enclave package and separately provision the transformed GPU weights to the cloud instance.
- Keep decryption authority with an on-premises key broker rather than giving the cloud parent host the decryption key.

**Analogy:** Send a locked suitcase to a warehouse. The warehouse can store and move it, but the owner retains control over when and where it can be opened.

**Why it matters:** Copying the encrypted package from cloud storage should not reveal its contents, assuming sound cryptography and key management. The transformed GPU package is not necessarily encrypted while in use.

## 5. Verify the enclave before releasing keys

AWS Nitro Enclaves provide the reference trusted execution environment (TEE) for CipherWeave.

- Start an enclave on a compatible EC2 parent instance.
- Obtain a signed Nitro attestation document containing measurements of the enclave and a fresh challenge and enclave-controlled public key as appropriate.
- The on-premises key broker verifies the attestation signature, trust chain, freshness and expected measurements against an approved policy.
- Bind key delivery to the verified enclave's public key so the parent host cannot simply intercept the usable secret.
- Decrypt the protected model assets inside the enclave into its isolated RAM-backed filesystem during bootstrapping. Avoid writing decrypted assets to persistent storage.

**Analogy:** A vault sends a signed identity card and evidence of its approved construction to the owner. Only after checking that evidence does the owner send a key that the vault itself can open.

**Why it matters:** The host should not receive usable decryption keys or directly read the enclave's isolated memory under the TEE's documented threat model. Attestation verifies measured identity and configuration; it does not prove that the software is free from vulnerabilities. A RAM filesystem is not inherently encrypted.

## 6. Establish an encrypted connection to the enclave

- Use an SSH tunnel authenticated with your own on-premises public/private keypair and verify the enclave endpoint's identity.
- Terminate the protected session inside the enclave, not on the EC2 parent host.
- Nitro Enclaves have no direct external network interface; the parent host can relay encrypted traffic between TCP and virtual sockets (`vsock`).
- Keep prompts and responses encrypted across the untrusted relay.

**Analogy:** A courier carries sealed letters between your office and the vault. The courier can see the envelopes and delivery times, but should not be able to read the letters.

**Why it matters:** Network interception or access to the relay should not expose message contents when the tunnel is correctly authenticated and terminated. Traffic sizes and timing may still be observable.

## 7. Split inference between the enclave and GPU

| Trusted enclave CPU | Untrusted host GPU |
| --- | --- |
| Tokenization and embeddings | Large linear projections |
| Secret transformation matrices | Transformed model weights |
| Normalization and positional encoding | Output projection and feed-forward computation |
| Attention and KV cache | High-throughput matrix multiplication |
| Final token scoring, sampling and decoding | Transformed residual states and other intermediate tensors |

For example, a user asks **“What colour is the sky?”**

- **Tokenization:** Inside the enclave, split the question into token IDs, like looking up words or word fragments in a dictionary.
- **Embeddings:** Convert token IDs into vectors of numbers representing learned features.
- **Scrambling:** Transform the embeddings using the secret matrix before sending the hidden representation to the GPU.
- **RMSNorm:** Stabilise the magnitude of the numbers, like an automatic volume controller. Orthogonal transformations preserve the norm; learned scaling must be handled consistently in the transformed weights.
- **Q, K and V projections:** The GPU calculates numerical queries (what to look for), keys (what can be matched) and values (what information to retrieve).
- **RoPE:** The enclave applies position-dependent rotations to queries and keys, like clock hands that help distinguish word order.
- **Attention:** The enclave determines which previous tokens are relevant to the current prediction, like consulting the relevant pages of a notebook.
- **KV cache:** Keep the keys and values needed for future attention calculations in enclave memory. This avoids recomputing the entire history for every new token.
- **Output projection and MLP:** Send the attention result and transformed residual stream to the GPU for further mathematical processing. The intended GPU implementation returns a transformed hidden state for the next layer.
- **Repeat:** Alternate between enclave and GPU for each transformer layer (for example, 32 layers in a representative Llama configuration).
- **Predict:** Inside the enclave, reverse the final hidden-state transformation, score possible next tokens and select one, such as “blue”. Temperature, top-p sampling and repetition penalties control the selection.
- **Return:** Repeat until generation finishes, decode the selected tokens into readable text and return the response through the protected connection. Release session caches and temporary state; secure memory erasure requires additional guarantees.

**Why it matters:** Raw text, token IDs, secret matrices, the stored KV cache and final token selection can remain inside the trusted boundary. The GPU still observes intermediate numerical information. Keeping a cache inside the enclave does not prevent the host from recording tensors that pass through it.

## 8. How the protection layers work together

| Layer | Intuitive purpose | Protection mechanism |
| --- | --- | --- |
| Private fine-tuning | Keep your customised recipe private | Proprietary model weights; not encryption |
| Encrypted model package | Lock the suitcase before shipping | HPKE / authenticated envelope encryption |
| Attestation-gated key release | Check the vault before handing over its key | Hardware-backed attestation and on-premises key policy |
| Enclave memory isolation | Open the suitcase only inside the vault | Hardware-enforced isolation |
| Encrypted transport | Send sealed letters to the vault | Authenticated SSH tunnel terminating inside the enclave |
| Transformed GPU computation | Outsource calculations in a different coordinate system | Mathematical obfuscation; confidentiality requires validation |
| Private token selection | Keep the final answer inside the office until delivery | Enclave-local scoring, sampling and decoding |

These layers address different exposure points: storage, network transport, key custody, trusted CPU execution and untrusted GPU execution. Their combination is intended to reduce the trust placed in the cloud host, not to establish that every byte is encrypted at every moment.

## 9. Threat model and security boundaries

CipherWeave targets an adversary with access to the cloud parent host, GPU memory or enclave–GPU communication, including a compromised privileged host administrator. It assumes the on-premises environment, key broker, approved enclave software, cryptographic implementations and underlying TEE trust mechanisms are trustworthy.

| Asset or observation | Intended exposure to the untrusted host |
| --- | --- |
| Encrypted enclave package | Ciphertext visible |
| Original private prompts and decoded responses | Not directly provisioned; protected by enclave and tunnel |
| Secret transformation matrices and decryption keys | Not intentionally exposed |
| Original fine-tuned model checkpoint | Not intentionally exposed |
| Transformed GPU weights and hidden states | Visible |
| Ordinary Q, K, V projections and attention outputs | Visible in the reference split design |
| Traffic timing, lengths and operation metadata | Potentially visible |

### Important distinction: obfuscation is not encryption in use

For a projection with transformed weights `T⁻¹W_Q`, the GPU computes `(xT)(T⁻¹W_Q) = xW_Q`. Thus Q is mathematically equivalent to the ordinary projection even though its input was transformed. The same issue applies to K and V, and ordinary attention outputs can also be exposed.

Unknown fine-tuned weights and secret transformations may complicate reconstruction, but do not prove that reconstruction is impossible. Known or chosen inputs, public base-model weights, repeated observations and learned inversion techniques must be considered. An untrusted GPU may also alter results, so confidentiality and computation integrity are separate concerns.

CipherWeave therefore does **not** currently establish full cryptographic confidentiality during GPU execution or guarantee that every cloud administrator is unable to infer plaintext. Stronger guarantees would require a validated protocol or an appropriate attested confidential GPU environment, with its own explicit threat model.

## 10. Hosting in any cloud: portability by design

CipherWeave separates the application and mathematical transformations from provider-specific attestation and trusted execution services. AWS Nitro Enclaves are the reference design, not a universal cloud interface.

- **AWS:** Nitro Enclave, EC2 parent host, virtual socket relay and external key broker.
- **Azure or Google Cloud:** Candidate confidential VM or TEE offerings, subject to verification of the available isolation, attestation and GPU connectivity properties.
- **Other clouds or private infrastructure:** A compatible hardware-backed TEE, external attestation verifier and accelerator communication mechanism.

For each deployment, adapt the attestation verifier, approved measurements, key-release policy, secure transport and GPU bridge. Verify that the selected platform actually isolates the trusted workload from the relevant privileged administrators. A confidential VM does not automatically provide the same boundary as a Nitro Enclave, and a conventional GPU remains outside that boundary unless independently protected.

**Why it matters:** The architecture can be adapted without surrendering key ownership to a particular cloud provider. Portability is a design goal, not a claim of tested support across all providers.

## 11. Research and validation roadmap

- [ ] Validate transformed model mathematics, including nonlinear layers, normalization, residuals and final logits.
- [ ] Compare token predictions and numerical accuracy with the original fine-tuned model.
- [ ] Measure prompt and response reconstruction success against an observer of GPU tensors, including known-input and chosen-input scenarios.
- [ ] Evaluate recovery of proprietary weights and secret transformations using public base-model information and repeated observations.
- [ ] Validate attestation freshness, measurement policy, key binding, encrypted deployment and enclave-terminated transport.
- [ ] Evaluate malicious GPU outputs, replay, metadata leakage and session cleanup.
- [ ] Benchmark time to first token, tokens per second, CPU/GPU memory and enclave–GPU communication overhead.
- [ ] Document provider-specific trust assumptions and validate portability on additional platforms.

## 12. Intended use cases

- Healthcare assistants processing sensitive clinical information.
- Financial services assistants handling proprietary research or customer information.
- Enterprise knowledge assistants working with internal documents.
- Government and research workloads requiring greater control over model assets and data.

These are prospective applications, not claims of regulatory compliance or production readiness.

## Research status

CipherWeave is presented as a research architecture. The central research question is whether secret weight transformations and proprietary fine-tuning, combined with attested CPU isolation and conventional encryption, can provide useful resistance to reconstruction attacks while retaining the performance benefits of ordinary cloud GPUs. Security claims should be supported by a formal threat model, reproducible experiments and independent review.

## License & Attribution

This project is licensed under the **Apache License, Version 2.0** — see the [LICENSE](LICENSE) and [NOTICE](NOTICE) files for full details.

When using, modifying, or redistributing this software, please retain the `NOTICE` file and credit:
* **Author:** Wimal Perera (Bodiyabaduge Wimal Sathyajith Perera)
* **Contact:** wipelk41@gmail.com | wimal.perera@live.vu.edu.au
* **LinkedIn:** https://www.linkedin.com/in/wimalperera/

### Acknowledgments
This research and software development was supported by funding from the **Institute for Sustainable Industries and Liveable Cities (ISILC), Victoria University**, Melbourne, Australia, under the PhD supervision of **Khandakar Ahmed - Associate Professor in IT** (khandakar.ahmed@vu.edu.au).

