# Copyright 2026 Wimal Perera (Bodiyabaduge Wimal Sathyajith Perera)
# Contact: wipelk41@gmail.com | wimal.perera@live.vu.edu.au
# LinkedIn: https://www.linkedin.com/in/wimalperera/
# Supported by: Institute for Sustainable Industries and Liveable Cities (ISILC), Victoria University, Melbourne, Australia
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ==============================================================================
# OVERVIEW: WHAT DOES THIS PROGRAM DO?
# ==============================================================================
# Imagine you have a folder full of huge, top-secret AI files (the "enclave
# secrets" from earlier), and you need to pack them up and ship them safely to a
# secure vault ("broker").
#
# Because RSA public-key encryption is great for small secrets (like passwords)
# but too slow and size-limited for multi-gigabyte folders, this program uses a
# classic two-layer technique called "Envelope Encryption":
#
#   1. THE MASTER PADLOCK (RSA Keypair):
#      - Checks if a master RSA padlock (Public Key) and physical key (Private Key)
#        already exist. If not, it creates a brand-new 4096-bit pair.
#
#   2. THE ONE-TIME KEY & ENVELOPE (DEK + Wrapped DEK):
#      - Generates a brand-new, ultra-fast symmetric key ("DEK" = Data Encryption Key).
#      - Locks that DEK inside a tiny digital envelope using the master RSA padlock,
#        saving it as 'wrapped_dek.bin'.
#
#   3. STREAMING ASSEMBLY LINE (Forked Pipe + Tar + AES-GCM):
#      - Rather than zipping the entire multi-gigabyte folder onto your hard drive
#        first (which wastes disk space and time), the program clones itself into
#        two workers connected by a virtual conveyor belt ("pipe"):
#          * Worker A (Child): Packs the folder into a continuous '.tar' stream and
#            shoves it onto the conveyor belt.
#          * Worker B (Parent): Grabs 16 MB boxes off the belt one at a time,
#            numbers each box so nobody can reorder or delete one, locks each box
#            with the DEK (AES-GCM), and writes them into 'sealed_bundle.enc'.
# ==============================================================================

# --- STEP 1: IMPORTING TOOLS (LIBRARIES) ---

# 'os' lets Python create folders, manage file permissions, create virtual
# pipes (conveyor belts), and split the program into two parallel processes.
import os

# 'struct' packs plain Python numbers (like chunk lengths or box numbers) into
# exact, fixed-size binary byte sequences so any computer can read them reliably.
import struct

# 'tarfile' bundles an entire folder of files into a single continuous stream
# of bytes (like putting all items in a folder into one long roll of bubble wrap).
import tarfile

# 'hashes' and 'serialization' provide cryptographic fingerprinting (SHA-256)
# and tools to save/load keys in standard PEM text format.
from cryptography.hazmat.primitives import hashes, serialization

# 'padding' and 'rsa' implement RSA public-key encryption (our asymmetric master
# padlock that anyone can lock, but only the private key holder can unlock).
from cryptography.hazmat.primitives.asymmetric import padding, rsa

# 'AESGCM' is an industry-standard, hardware-accelerated symmetric cipher. It
# uses one shared password to lock huge amounts of data rapidly AND adds a
# tamper-evident seal to every chunk.
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


# --- STEP 2: CONSTANTS ---

# Define the size of each data box on our conveyor belt:
# 16 * 1024 * 1024 bytes = 16 Megabytes (MB) per chunk.
CHUNK_SIZE = 16 * 1024 * 1024


# ==============================================================================
# FUNCTION 1: ENSURING THE MASTER PADLOCK & KEY EXIST (RSA KEYPAIR)
# ==============================================================================
def ensure_keypair(priv_path="./certs/broker_priv.pem", pub_path="./certs/broker_pub.pem"):
    """
    Looks for an existing RSA Public Key (the open padlock). If found, loads and
    returns it. If not, generates a fresh 4096-bit RSA Private/Public keypair,
    saves both to disk, locks down permissions on the private key, and returns
    the public key.
    """
    # Make sure the target directory (e.g., "../certs") exists; create it if missing.
    os.makedirs(os.path.dirname(priv_path), exist_ok=True)

    # Check if the public padlock already exists so we don't accidentally overwrite
    # an existing keypair.
    if os.path.exists(pub_path):
        with open(pub_path, "rb") as f:
            # Read the PEM file and convert it back into a usable Python key object.
            return serialization.load_pem_public_key(f.read())

    # If no key exists yet, forge a heavy-duty 4096-bit RSA private key.
    # (65537 is the universal standard mathematical exponent used in RSA).
    priv = rsa.generate_private_key(public_exponent=65537, key_size=4096)

    # Save the secret Private Key to disk in standard PEM format without a password
    # wrapper (since automated scripts/services need to read it directly).
    with open(priv_path, "wb") as f:
        f.write(priv.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ))

    # Lock down file permissions to '0o600' (read/write ONLY for the file owner;
    # completely invisible/unreadable to all other users on the machine).
    os.chmod(priv_path, 0o600)

    # Extract the matching Public Key (the open padlock) and save it to disk so
    # any build script can use it to seal bundles.
    with open(pub_path, "wb") as f:
        f.write(priv.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        ))

    # Return the public key so we can immediately use it to lock our DEK.
    return priv.public_key()


# ==============================================================================
# FUNCTION 2: ARCHIVING AND ENCRYPTING THE SECRET FOLDER
# ==============================================================================
def seal_bundle(src_dir="./build_artifacts/enclave_secrets", out_dir="./build_artifacts"):
    """
    Packs everything inside 'src_dir' into a streaming archive, encrypts it in
    16 MB chunks using a one-time AES-256 key, and locks that AES key inside
    'wrapped_dek.bin' using the RSA public key.
    """
    # Step A: Grab the RSA Public Key (our master padlock).
    pub_key = ensure_keypair()

    # Step B: Generate a brand-new, random 256-bit Data Encryption Key (DEK).
    # This single key will be used to rapidly encrypt all the heavy files.
    dek = AESGCM.generate_key(bit_length=256)

    # Step C: Lock ("wrap") the 256-bit DEK using the RSA Public Key and OAEP
    # padding (modern security padding that prevents mathematical attacks on RSA).
    wrapped_dek = pub_key.encrypt(
        dek,
        padding.OAEP(
            mgf=padding.MGF1(hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )

    # Save the locked DEK to disk. Only whoever holds 'broker_priv.pem' can open
    # this file to retrieve the DEK!
    with open(os.path.join(out_dir, "wrapped_dek.bin"), "wb") as f:
        f.write(wrapped_dek)

    # Step D: Initialize our fast AES-GCM cipher engine with the raw DEK.
    aesgcm = AESGCM(dek)

    # Step E: Set up an OS-level "Pipe" (a one-way memory conveyor belt with a
    # read end and a write end) and call 'os.fork()' to split this running program
    # into two identical processes running side-by-side:
    #   - Child process (pid == 0): Bundles the folder into a tar stream.
    #   - Parent process (pid > 0): Reads chunks from the pipe and encrypts them.
    read_fd, write_fd = os.pipe()
    pid = os.fork()

    if pid == 0:
        # --- WORKER A: CHILD PROCESS (THE PACKER) ---
        # Close the reading end of the conveyor belt since this worker only writes.
        os.close(read_fd)

        # Wrap the raw pipe descriptor as a binary file stream and stream-tar
        # ('mode="w|"') the entire source directory directly into the pipe without
        # ever writing an unencrypted .tar file to disk!
        with os.fdopen(write_fd, "wb") as pipe_out:
            with tarfile.open(fileobj=pipe_out, mode="w|") as tar:
                tar.add(src_dir, arcname=".")

        # Immediately exit the child process cleanly once packing finishes.
        os._exit(0)

    else:
        # --- WORKER B: PARENT PROCESS (THE ENCRYPTOR) ---
        # Close the writing end of the conveyor belt since this worker only reads.
        os.close(write_fd)

        # 'idx' tracks the sequential box number (0, 1, 2, ...).
        idx = 0
        out_path = os.path.join(out_dir, "sealed_bundle.enc")

        with os.fdopen(read_fd, "rb") as pipe_in, open(out_path, "wb") as out_f:
            while True:
                # Pull up to 16 MB of packed tar data off the conveyor belt.
                chunk = pipe_in.read(CHUNK_SIZE)
                if not chunk:
                    # Conveyor belt is empty and Child closed its end—we're done!
                    break

                # Generate a unique 12-byte random "Nonce" (Number Used Once) for
                # this specific chunk so identical chunks encrypt differently.
                nonce = os.urandom(12)

                # Encrypt the chunk with AES-GCM.
                # Crucial security detail: we pass 'struct.pack("!Q", idx)' (the
                # 8-byte box number) as Additional Authenticated Data (AAD). That
                # means the box number is mathematically baked into the tamper seal—
                # an attacker cannot swap box #1 and box #2 or drop a box without
                # breaking decryption!
                ct = aesgcm.encrypt(nonce, chunk, struct.pack("!Q", idx))

                # Write a self-describing record to 'sealed_bundle.enc':
                #   [4-byte ciphertext length] + [12-byte nonce] + [encrypted data]
                # Packing the length first tells the receiver exactly how many bytes
                # to read for each box when unsealing later.
                out_f.write(struct.pack("!I", len(ct)) + nonce + ct)
                idx += 1

            # Write a 4-byte '0' at the very end as an explicit "End-of-File" marker
            # so the receiver knows the stream finished cleanly and wasn't cut off.
            out_f.write(struct.pack("!I", 0))

        # Wait for the child packer process to finish shutting down completely.
        os.waitpid(pid, 0)

    print("Sealed wrapped_dek.bin and sealed_bundle.enc successfully.")


# Standard Python entry point: run seal_bundle() when executed directly.
if __name__ == "__main__":
    seal_bundle()