#### Why AWS Nitro Enclaves Were Chosen for the PoC

The fundamental objective of ConfAICloud is to enable organisations to host their proprietary Large Language Models (LLMs) in public cloud environments while maintaining control over their sensitive data, model assets and cryptographic keys.

In a conventional cloud-hosted AI deployment, encrypting data at rest and in transit is relatively straightforward. However, protecting data **during computation** is considerably more challenging. Once encrypted data is decrypted for processing, it resides in memory, where it may be accessible to privileged administrators or compromised operating system components.

AWS Nitro Enclaves were chosen for the ConfAICloud Proof of Concept (PoC) because they provide a hardware-backed, isolated execution environment that addresses several of these security challenges without requiring the entire LLM to run inside a trusted execution environment.

##### 1. Creating a Private Execution Environment Within the Public Cloud

Most modern AWS EC2 instances are built on the AWS Nitro System, which uses the Nitro Hypervisor to manage and isolate computing resources.

A supported, enclave-enabled EC2 instance can host multiple independent Nitro Enclaves, subject to the supported enclave limits and its available RAM and vCPU capacity. Each enclave is allocated a dedicated portion of the parent instance's RAM and vCPUs at launch.

Applications can be packaged as Docker images, converted into Enclave Image Files (EIFs) using the AWS Nitro CLI, and subsequently launched as isolated virtual machines.

The important distinction between a conventional Docker container and a Nitro Enclave is where the isolation is enforced. While conventional containers rely primarily on operating system-level isolation, Nitro Enclaves rely on isolation enforced by the Nitro Hypervisor.

This prevents processes, applications, operating system kernels and even privileged root administrators of the parent EC2 instance from directly accessing the enclave's allocated memory and execution environment under the Nitro security model.

An intuitive way to think about a Nitro Enclave is as a private vault located inside a rented building. Although the building belongs to the cloud provider, the occupants and administrators of the building cannot directly inspect the contents of the vault.

For ConfAICloud, this provides a protected environment in which sensitive operations such as tokenisation, model asset decryption, secret matrix transformations, attention computation, conversation memory management and output token selection can take place.

##### 2. Building the Enclave Image: PoC vs. Production

An important aspect of establishing a confidential execution environment is controlling how the software running inside that environment is built, packaged and deployed.

AWS Nitro Enclaves use Enclave Image Files (EIFs) to package the application, operating system, runtime libraries and other dependencies required to launch an enclave.

The general image preparation process consists of three stages:

1. Define the application environment and dependencies using a Dockerfile.
2. Build a Docker image containing the application and its dependencies.
3. Convert the Docker image into an EIF using the AWS Nitro CLI.

The resulting EIF is then used to launch the Nitro Enclave.

**2.1. Build and Deployment Approach Used in the Implemented PoC**

In the current ConfAICloud PoC, the `Dockerfile.enclave`, together with the necessary application build context, is uploaded to the AWS EC2 parent instance. Both the Docker image and the resulting EIF are built directly within the EC2 instance.

The workflow is as follows:

```text
On-Premises Development Machine
        |
        | Upload Dockerfile.enclave
        | and required application files
        v
AWS EC2 Parent Instance
        |
        | Build Docker Image
        v
Enclave Docker Image
        |
        | nitro-cli build-enclave
        v
Enclave Image File (EIF)
        |
        | nitro-cli run-enclave
        v
Running Nitro Enclave
```

This approach was deliberately adopted to simplify the iterative development and testing process during the PoC.

Enclave images containing Python runtimes, PyTorch, machine learning libraries, tokenisers and other AI-related dependencies can become relatively large. During development, frequent application changes may require repeatedly rebuilding the Docker image, generating a new EIF, uploading it to AWS and restarting the enclave.

Repeatedly transferring large EIF files from an on-premises development machine to AWS would introduce unnecessary network bandwidth consumption, upload delays and development overhead.

By building both the Docker image and the EIF directly on the EC2 instance, the PoC benefits from:

- Reduced network bandwidth consumption.
- Faster iterative development and testing.
- Avoidance of repeated uploads of large EIF files.
- Reuse of locally cached Docker image layers.
- Faster enclave rebuild and restart cycles.
- Simplified troubleshooting of the enclave application.

However, this is a development-oriented optimisation rather than the preferred security architecture for a production deployment.

Because the build process takes place within the parent EC2 instance, the application source files, Docker build context, intermediate image layers and generated EIF may be accessible to privileged administrators of that instance before the enclave is launched.

Furthermore, if the build environment is compromised, an attacker could potentially modify the application or its dependencies before the EIF is generated.

Consequently, cryptographic measurements obtained from a cloud-built EIF should not automatically be considered trustworthy merely because they were generated by the Nitro CLI. The expected measurements must correspond to an independently verified and authorised application image.

**2.2. Recommended Production Approach: On-Premises Air-Gapped Image Construction**

For a security-hardened production deployment, ConfAICloud recommends moving the entire enclave image construction process outside the cloud provider's infrastructure and into a customer-controlled, air-gapped Linux build environment.

AWS Nitro CLI supports building EIFs on Linux environments outside AWS, allowing enclave image construction to be separated from enclave deployment and execution.

Under this production approach, the `Dockerfile.enclave`, application source files, build dependencies and image construction tools are maintained within a trusted on-premises environment.

The complete Docker image and EIF are built locally before the final deployment artefact is transferred to AWS.

```text
ON-PREMISES — TRUSTED AIR-GAPPED ENVIRONMENT

Dockerfile.enclave + Application Source
        |
        | Build Docker Image
        v
Enclave Docker Image
        |
        | nitro-cli build-enclave
        v
Enclave Image File (EIF)
        |
        +-- Generate Trusted PCR Measurements
        |
        +-- Sign EIF Using Customer-Controlled Key
        |
        +-- Register Approved Measurements
        |   with On-Premises Key Broker
        |
        | Controlled Artefact Export
        v
============================================
       CUSTOMER / CLOUD TRUST BOUNDARY
============================================
        |
        | Upload Approved EIF
        v
AWS EC2 Parent Instance
        |
        | nitro-cli run-enclave
        v
Running Nitro Enclave
        |
        | Cryptographic Remote Attestation
        v
On-Premises Key Broker
        |
        | Verify Against Trusted Measurements
        |
        | Release Protected Decryption Material
        v
Authorised Confidential Inference Engine
```

The recommended production build and deployment sequence is as follows:

1. Prepare the enclave application and `Dockerfile.enclave` within the customer's trusted on-premises environment.
2. Import verified and version-pinned software dependencies into the air-gapped build environment through a controlled process.
3. Build the enclave Docker image locally.
4. Convert the Docker image into an EIF using the AWS Nitro CLI.
5. Generate the cryptographic measurements associated with the approved EIF, including PCR0, PCR1 and PCR2.
6. Optionally sign the EIF using a customer-controlled private signing key and register the corresponding signing certificate measurement, PCR8.
7. Register the approved cryptographic measurements and key-release policies with the on-premises key broker.
8. Export the final EIF through a controlled artefact transfer process.
9. Upload the approved EIF and separately encrypted model assets to the AWS EC2 parent instance.
10. Launch the Nitro Enclave and perform remote attestation before releasing any sensitive decryption material.

This approach introduces an additional security layer by establishing the trusted software build process independently of the cloud provider.

The cloud provider is responsible for hosting and executing the approved enclave image, rather than constructing the application that will ultimately be entrusted with the customer's sensitive information.

**2.3. Why On-Premises Image Construction Strengthens Confidentiality**

An intuitive way to understand the difference between the PoC and production approaches is to imagine constructing a private vault.

In the PoC, the components of the vault are delivered to a rented building, where the vault is assembled. This is convenient when the design is frequently changing, but the building's administrators may have opportunities to observe or interfere with the assembly process.

In the production approach, the vault is constructed, inspected and approved within the customer's own secure facility. Its identifying fingerprint is recorded before it is delivered to the rented building.

When the vault is installed, the customer independently verifies that its fingerprint matches the original approved design before allowing any sensitive material to be placed inside it.

Similarly, building the EIF within an air-gapped on-premises environment provides several security advantages:

- The original source repository and software build process remain under the customer's control.
- Intermediate Docker image layers and build artefacts do not need to be uploaded to AWS.
- Build-time signing keys and other sensitive credentials remain outside the cloud infrastructure.
- The cloud provider is removed from the trusted software construction process.
- Trusted EIF measurements are generated independently of the AWS deployment environment.
- Unauthorised modifications to measured EIF components can be detected during remote attestation.
- The on-premises key broker can reject modified or unauthorised enclave images before releasing decryption material.
- The risk of cloud-side software supply chain tampering is reduced.

However, an EIF is not inherently an encrypted artefact. Application code and other unencrypted contents packaged inside the EIF may still be inspected by someone who obtains the file.

Therefore, proprietary model assets, secret scrambling matrices, long-lived private keys and other sensitive information must not be embedded in plaintext within the EIF.

Instead, ConfAICloud protects sensitive model assets separately using cryptographic encryption and provisions the necessary decryption material only after successful remote attestation.

This distinction is fundamental: **on-premises image construction protects the integrity of the software build process, while encryption and attestation-gated key release protect the confidentiality of sensitive assets.**

##### 3. Minimising the Opportunities for Unauthorised Data Access

Creating an isolated execution environment is only the first step. It is equally important to minimise the number of channels through which sensitive information could leave that environment.

AWS Nitro Enclaves are deliberately designed with a minimal attack surface. Unlike conventional virtual machines, they do not have direct access to:

- External networks or network interfaces.
- Persistent storage devices.
- GPUs attached to the parent EC2 instance.
- PCI, USB or other external peripheral devices.
- Conventional external administrative access mechanisms, such as direct SSH access.

Their communication with the parent EC2 instance takes place through virtual sockets (virtio-vsock).

Returning to the private vault analogy, the enclave has no conventional doors or windows. Instead, it has a controlled communication channel through which the application can exchange information with the outside world.

This restricted architecture reduces the opportunities for unauthorised access and allows ConfAICloud to explicitly control what information crosses the enclave's security boundary.

##### 4. Keeping Decrypted Model Assets Exclusively in Isolated RAM

Although model assets can be encrypted before uploading them to the cloud, they must eventually be decrypted before they can be used by the inference engine.

The challenge is therefore not simply how to encrypt the model, but how to ensure that its decrypted components are not exposed to the untrusted parent EC2 instance.

Since Nitro Enclaves do not have access to persistent block storage, they can use RAM-backed filesystems within their isolated memory.

In the ConfAICloud architecture, a dedicated directory such as `/tmp/enclave_secrets` can be explicitly configured as a `tmpfs` mount, with swap disabled, to store sensitive assets, including:

- Decrypted portions of the proprietary, weight-obfuscated LLM.
- Secret scrambling matrices and their inverses.
- Token embedding and output projection weights.
- Sensitive configuration files.
- Cryptographic keys and other secret material.

This allows these decrypted assets to reside within the enclave's dedicated, hardware-isolated RAM rather than on persistent storage accessible to the parent EC2 instance.

An intuitive analogy is opening a locked document inside a private vault, reading it there, and never allowing an unlocked copy to leave the vault.

When the enclave is terminated, its volatile RAM-backed filesystem and its contents are lost. A newly launched enclave must obtain the necessary decryption material again before it can access the encrypted assets.

This eliminates the need to retain decrypted model assets on persistent cloud storage.

##### 5. Establishing Secure Communication With the Enclave

An isolated execution environment would have limited practical value if external applications could not securely communicate with it.

Although Nitro Enclaves do not have direct external network access, applications can communicate with them through TCP-to-vsock forwarding proxies running on the parent EC2 instance.

ConfAICloud uses this mechanism to establish an end-to-end encrypted communication channel between the customer's on-premises environment and the Nitro Enclave.

By implementing an SSH or TLS endpoint that terminates inside the enclave, and authenticating that endpoint through a trusted mechanism, the parent EC2 instance acts only as an intermediary that forwards encrypted traffic. It does not need access to the plaintext contents of the communication.

This communication channel can be used to transfer:

- Sensitive user prompts.
- Generated LLM responses.
- Encrypted model assets.
- Cryptographic attestation documents.
- Protected decryption material.

An intuitive way to understand this mechanism is to imagine sending locked containers through an untrusted delivery service. The delivery service can transport the containers but cannot open them because it does not possess the necessary keys.

Similarly, the parent EC2 instance can observe and forward encrypted network traffic, but the sensitive contents are decrypted only at the authorised endpoints.

This allows ConfAICloud to communicate securely with its enclave without treating the parent EC2 operating system as a trusted intermediary.

##### 6. Verifying That the Enclave Has Not Been Tampered With

Hardware isolation and encrypted communication address several important security challenges. However, another fundamental question remains:

**How can the customer independently verify that the application running inside the enclave is the original, authorised application rather than a modified version designed to extract sensitive information?**

AWS Nitro Enclaves address this challenge through cryptographic remote attestation.

During enclave startup, the enclave can request a digitally signed attestation document containing cryptographic measurements of its execution environment, including its operating system and application image.

These measurements act like digital fingerprints. An unauthorised modification to the measured components of the Enclave Image File would produce different cryptographic measurements.

In the recommended production architecture, the reference measurements are generated during the trusted, on-premises EIF construction process and registered with the customer's key broker before the EIF is uploaded to AWS.

The on-premises key broker independently verifies the attestation document by checking:

- The authenticity of the attestation document using the AWS Nitro Attestation certificate chain.
- The integrity of the measured enclave image against predefined trusted measurements.
- The freshness of the attestation using a challenge nonce.
- The public key generated within the enclave and included in the signed attestation document.
- The approved signing certificate measurement, where EIF signing is used.
- Compliance with the customer's predefined security and key-release policies.

Only after all required verification checks succeed does the key broker release the necessary decryption material, cryptographically protected for the attested enclave.

If anyone modifies the measured components of the EIF without authorisation, the resulting measurements will no longer match the customer's approved reference measurements. The key broker will consequently reject the attestation and withhold the decryption material.

An intuitive analogy is a bank vault that requires both a valid identity and a matching fingerprint before releasing its contents.

Remote attestation does not physically prevent someone from modifying an EIF. Instead, it prevents an unauthorised, modified enclave from obtaining the sensitive decryption material required to operate ConfAICloud, provided the attestation and key-release policies are correctly enforced.

The combination of independently constructed enclave images, customer-approved measurements and remote attestation establishes a chain of trust that begins within the customer's on-premises environment and extends into the cloud-hosted enclave.

##### 7. Maintaining Customer Ownership of Cryptographic Keys

A further objective of ConfAICloud is to ensure that the authority to decrypt sensitive model assets remains under the customer's control rather than being delegated to the cloud provider.

Before deployment, the enclave-resident portion of the proprietary, weight-obfuscated LLM and its associated secret assets are protected using Hybrid Public Key Encryption (HPKE).

The encrypted assets can then be uploaded to AWS EC2 without exposing their decrypted contents.

During enclave startup, the following sequence takes place:

1. The Nitro Enclave generates an ephemeral cryptographic key pair within its isolated memory.
2. The enclave obtains a signed attestation document that includes its cryptographic measurements and public key.
3. The attestation document is forwarded to the customer's on-premises key broker.
4. The key broker verifies the authenticity, integrity and freshness of the attestation against the customer's security policies and approved EIF measurements.
5. Upon successful verification, the key broker securely releases the necessary decryption material, bound to the enclave's attested public key.
6. The enclave recovers the decryption material using its corresponding private key.
7. The HPKE-protected model assets and secret scrambling matrices are decrypted into the enclave's isolated RAM-backed filesystem.
8. The confidential inference engine becomes operational.

Throughout this process, the customer's long-lived private keys remain outside AWS infrastructure. The parent EC2 instance does not receive usable plaintext decryption material.

This architecture avoids relying on AWS KMS for model decryption and key-release operations, while still leveraging the hardware-backed attestation capabilities of AWS Nitro Enclaves.

The distinction is that AWS provides the mechanism for establishing and verifying the isolated execution environment, while the customer retains the ultimate authority over whether that environment is authorised to access the protected assets.

##### 8. Combining Hardware-Isolated Computing With GPU Acceleration

Although AWS Nitro Enclaves provide a suitable environment for sensitive computation, they do not have direct access to GPUs.

Running an entire Large Language Model inside a CPU-based enclave would therefore introduce significant computational and performance limitations.

Rather than treating this limitation as a barrier, ConfAICloud adopts a split-inference architecture that separates sensitive operations from computationally expensive operations.

**Inside the trusted Nitro Enclave:**

- Decryption of protected model assets.
- Management of cryptographic keys and secret scrambling matrices.
- Tokenisation and token embedding.
- Secret transformations of hidden-state vectors.
- Attention computation and conversation memory management (KV cache).
- Output token scoring, selection and decoding.

**Outside the enclave, on the untrusted host GPU:**

- Storage of transformed proprietary model weights.
- Computationally expensive matrix multiplications.
- Query, Key and Value projections.
- Output projections and feed-forward neural network operations.

The secret transformations are designed to allow the GPU to perform mathematically compatible operations using transformed weights and hidden states, without requiring direct access to the original user text or the enclave's secret transformation matrices.

An intuitive analogy is a private office that outsources complex mathematical calculations to a powerful external calculator while retaining its confidential documents, secret transformation rules and final decision-making processes inside the office.

This approach aims to combine the security advantages of hardware-isolated execution with the computational performance of conventional GPUs.

However, the GPU remains outside the Nitro Enclave's hardware-enforced security boundary. The confidentiality of GPU-visible intermediate tensors is therefore a separate security property that must be established through mathematical analysis and experimental validation of the weight-obfuscation mechanism.

##### 9. Comparing the PoC and Recommended Production Deployment

The current PoC prioritises development efficiency, whereas the recommended production architecture prioritises independent software integrity, customer-controlled trust and reduced exposure to cloud-side threats.

| Aspect | Implemented PoC | Recommended Production |
|---|---|---|
| Dockerfile location | Uploaded to AWS EC2 | Maintained on-premises |
| Docker image construction | AWS EC2 | Air-gapped on-premises machine |
| EIF construction | AWS EC2 | Air-gapped on-premises machine |
| Build dependencies | Resolved within AWS | Independently verified and imported on-premises |
| Intermediate build artefacts | Present within AWS | Retained on-premises |
| EIF reference measurements | Generated within AWS and requiring independent validation | Generated within a trusted on-premises environment |
| EIF signing | Optional development configuration | Customer-controlled on-premises signing recommended |
| Cloud-side image construction | Required | Not required |
| Repeated large EIF uploads | Avoided | Required for new approved releases |
| Development iteration speed | Faster | Controlled release process |
| Software supply chain trust | Includes cloud build environment | Customer-controlled build environment |
| Long-lived cryptographic private keys | On-premises | On-premises |
| Model asset encryption | HPKE | HPKE |
| Attestation and key-release authority | On-premises key broker | On-premises key broker |
| Primary objective | Functional validation and rapid iteration | Security-hardened confidential AI hosting |

The PoC and production architectures share the same fundamental runtime security model. The principal difference is where the trusted enclave software is constructed and where its reference measurements are established.

Moving the build process on-premises strengthens the overall architecture by reducing the number of cloud-side components that must be trusted.

##### 10. How These Capabilities Work Together

No single security mechanism is sufficient to address every confidentiality challenge associated with cloud-hosted LLM inference.

ConfAICloud combines several complementary protection mechanisms, each addressing a different aspect of the problem.

| Security mechanism | Purpose |
|---|---|
| Air-gapped on-premises image construction | Establishes an independently controlled software build environment and reduces cloud-side supply chain risks. |
| Customer-controlled EIF signing | Establishes the provenance of approved enclave images without exposing the private signing key to AWS. |
| Independently generated PCR measurements | Provides trusted reference measurements for remote attestation. |
| Proprietary fine-tuning and adapter merging | Creates customised model weights that are not identical to the publicly available base model. |
| Secret weight transformations | Obfuscates GPU-resident model weights and selected intermediate representations. |
| HPKE encryption | Protects sensitive enclave-resident model assets before deployment and during storage. |
| Nitro Hypervisor isolation | Protects enclave-resident memory and computation from direct access by the parent EC2 instance. |
| RAM-backed filesystem | Keeps decrypted model assets and sensitive material away from persistent storage. |
| End-to-end SSH or TLS encryption | Protects sensitive communication between the customer's environment and the enclave. |
| Cryptographic remote attestation | Verifies that the enclave is running the approved application image before secrets are released. |
| On-premises key broker | Maintains customer-controlled cryptographic key management and authorisation independently of AWS KMS. |
| Split CPU–GPU inference | Enables sensitive operations to remain inside the enclave while delegating expensive computations to conventional GPUs. |

Together, these mechanisms establish a layered security architecture that addresses the confidentiality and integrity of sensitive assets throughout the software construction, deployment, storage, transmission and enclave-resident computation lifecycle.

Mathematical obfuscation is additionally used to reduce information exposure during external GPU computation.

##### 11. Why AWS Nitro Enclaves Are a Suitable Foundation for ConfAICloud

AWS Nitro Enclaves were selected for the initial ConfAICloud PoC because they provide the fundamental capabilities required to establish a hardware-isolated, remotely attestable execution environment within a conventional cloud-hosted GPU infrastructure.

More importantly, they allow ConfAICloud to separate four fundamental responsibilities:

- **The customer constructs, approves and optionally signs the trusted enclave software.**
- **The cloud provider supplies the computing infrastructure.**
- **The trusted enclave performs sensitive operations.**
- **The customer retains control over cryptographic keys and authorisation.**

In the implemented PoC, enclave image construction takes place within AWS to optimise development efficiency and avoid repeated large image uploads.

In the recommended production architecture, the software build process, image signing, trusted measurement generation, proprietary model preparation and long-lived cryptographic key management are moved into the customer's trusted on-premises environment.

AWS is consequently treated primarily as a provider of computing resources and hardware-backed isolation, rather than as the authority responsible for constructing the trusted application or controlling access to the customer's secrets.

The long-term vision of ConfAICloud, however, is not limited to AWS Nitro Enclaves.

The objective is to establish a cloud-agnostic confidential AI hosting architecture that can be adapted to other cloud providers and private infrastructure offering equivalent trusted execution environments, hardware-backed isolation and remote attestation capabilities.

AWS Nitro Enclaves therefore serve as the initial implementation platform for validating the broader ConfAICloud architecture: combining independently controlled software construction, customer-controlled encryption, attestation-gated secret provisioning, hardware-isolated execution, proprietary model fine-tuning and mathematical weight obfuscation to enable privacy-preserving, GPU-accelerated LLM inference on otherwise untrusted cloud infrastructure.

**Your Data. Your Keys. Your Model. Your Trusted Build. Any Cloud.**