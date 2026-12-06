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
# Imagine you want to send a secret letter to a friend who works inside a 
# high-security vault (an "enclave"), and you want them to send a secret reply 
# back to you.
#
# 1. Your friend creates a special padlock (Public Key) and keeps the only physical 
#    key (Private Key) inside their vault. They send you the open padlock.
# 2. You write your secret message, put it in a box, snap their padlock shut on it, 
#    and also slip a brand-new, shared secret password inside the box so they can 
#    reply to you later.
# 3. Your friend receives the locked box, uses their private key to unlock it, 
#    reads your message, and finds the shared reply password.
# 4. Your friend writes their reply, locks it using that shared password, and 
#    sends it back to you.
# 5. You use that same shared password to unlock and read their reply.
#
# In computer terms, this program implements "HPKE" (Hybrid Public Key Encryption)
# to securely send requests to and receive responses from a confidential AI server.
# ==============================================================================

# --- STEP 1: IMPORTING TOOLS (LIBRARIES) ---

# 'base64' turns raw, scrambled computer bytes (which look like gibberish or can
# break text-based internet protocols) into safe, standard text characters (A-Z, 0-9).
import base64

# 'os' allows Python to talk to your computer's operating system. We use it here
# specifically to generate truly unpredictable, random numbers for security.
import os

# X25519PublicKey is a specific, modern format for handling "Public Keys" (the 
# open padlocks anyone can use to lock a message, but nobody can use to unlock it).
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey

# ChaCha20Poly1305 is a super-fast, military-grade locking mechanism (cipher) that
# uses a single shared password to both lock (encrypt) and unlock (decrypt) data,
# while also ensuring nobody tampered with the data in transit.
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

# 'pyhpke' is a toolkit for Hybrid Public Key Encryption. It combines the convenience
# of public padlocks with the speed of shared-password encryption.
from pyhpke import AEADId, CipherSuite, KDFId, KEMId, KEMKey


# --- STEP 2: SETTING UP THE SECURITY RULES ---

# Here we define the exact mathematical "recipe" (CipherSuite) both the sender and
# receiver must agree on so their locks and keys fit together:
SUITE = CipherSuite.new(
    # 1. KEM (Key Encapsulation Mechanism): How we safely share a secret key using 
    #    public/private key pairs (using the X25519 curve and SHA-256 hashing).
    KEMId.DHKEM_X25519_HKDF_SHA256,
    
    # 2. KDF (Key Derivation Function): How we stretch and scramble raw random data
    #    into strong, usable encryption keys (using HKDF-SHA256).
    KDFId.HKDF_SHA256,
    
    # 3. AEAD (Authenticated Encryption with Associated Data): The actual lock used
    #    on the message itself (ChaCha20-Poly1305), which hides the message AND adds
    #    a tamper-evident seal.
    AEADId.CHACHA20_POLY1305,
)

# Think of APP_INFO as a unique "stamp" or "context label" burned into the encryption.
# Even if a hacker intercepts a message from another app using the same keys, it won't
# work here because the stamp ("nitro-confidential-openai-v1") won't match.
# (The 'b' before the quotes means this text is stored as raw computer bytes).
APP_INFO = b"nitro-confidential-openai-v1"


# ==============================================================================
# FUNCTION 1: CREATING THE VAULT'S LOCK AND KEY
# ==============================================================================
def generate_enclave_hpke_keypair():
    """
    Run by the RECEIVER (the secure server/enclave) at startup.
    Creates a matched pair: a Private Key (kept secret) and a Public Key (shared openly).
    """
    # Generate 32 bytes (256 bits) of pure cryptographic randomness from the OS,
    # and use our security recipe (SUITE) to mathematically forge a matched keypair.
    keypair = SUITE.kem.derive_key_pair(os.urandom(32))
    
    # Extract just the Public Key (the open padlock) and convert it into raw bytes
    # so it can be easily sent over the internet to anyone who wants to message us.
    pk_raw = keypair.public_key.to_public_bytes()
    
    # Return both the full keypair (kept inside the vault) and the public bytes (shared).
    return keypair, pk_raw


# ==============================================================================
# FUNCTION 2: LOCKING A REQUEST TO SEND TO THE SERVER
# ==============================================================================
def hpke_seal_request(recipient_pk_raw: bytes, plaintext_json: bytes) -> tuple[dict, bytes]:
    """
    Run by the SENDER (the user/client).
    Takes the server's public key and a secret message (plaintext_json), locks the
    message, and creates a one-time reply key so the server can answer back.
    """
    # Step A: Take the raw bytes of the server's public key and load them into a
    # structured format that our HPKE toolkit understands.
    pk_r = KEMKey.from_pyca_cryptography_key(
        X25519PublicKey.from_public_bytes(recipient_pk_raw)
    )
    
    # Step B: Establish a one-way encrypted session with the recipient.
    # - 'enc' (encapsulated key): A temporary, one-time public key generated just for 
    #   this single message. We must send this along with our message so the server 
    #   can mathematically reconstruct the same shared secret.
    # - 'sender_ctx': Our active encryption workspace/session.
    enc, sender_ctx = SUITE.create_sender_context(pk_r, info=APP_INFO)
    
    # Step C: Lock ("seal") the actual secret message (plaintext_json).
    # - 'ct' stands for Ciphertext (the scrambled, unreadable output).
    # - 'aad' (Additional Authenticated Data): A visible label ("openai-req") that 
    #   isn't secret, but is mathematically bound to the lock. If anyone alters this 
    #   label in transit, the lock will refuse to open.
    ct = sender_ctx.seal(plaintext_json, aad=b"openai-req")
    
    # Step D: Because HPKE is strictly one-way (Sender -> Receiver), we ask our session
    # to generate a brand-new, 32-byte secret password ("resp_key") that ONLY we and
    # the server will know. We will hold onto this to unlock the server's reply later.
    resp_key = sender_ctx.export(b"openai-resp-key", 32)
    
    # Step E: Package the temporary key ('enc') and scrambled message ('ct') into a
    # neat dictionary, converting raw bytes into readable Base64 text so it can be
    # sent over standard web APIs (like JSON). Also return 'resp_key' for local keeping.
    return {
        "enc_b64": base64.b64encode(enc).decode("ascii"),
        "ciphertext_b64": base64.b64encode(ct).decode("ascii"),
    }, resp_key


# ==============================================================================
# FUNCTION 3: UNLOCKING AN INCOMING REQUEST ON THE SERVER
# ==============================================================================
def hpke_open_request(recipient_keypair, envelope: dict) -> tuple[bytes, bytes]:
    """
    Run by the RECEIVER (the secure server/enclave).
    Takes its own secret keypair and the incoming package ('envelope'), unlocks the
    message, and derives the exact same reply key that the sender generated.
    """
    # Step A: Translate the Base64 text fields from the incoming package back into
    # raw computer bytes so the math functions can process them.
    enc = base64.b64decode(envelope["enc_b64"])
    ct = base64.b64decode(envelope["ciphertext_b64"])
    
    # Step B: Combine the sender's temporary key ('enc'), our own secret private key
    # ('recipient_keypair.private_key'), and the app stamp ('APP_INFO') to recreate the exact same
    # encryption session the sender had.
    skr = getattr(recipient_keypair, "private_key", recipient_keypair)
    recip_ctx = SUITE.create_recipient_context(enc, skr, info=APP_INFO)
    
    # Step C: Unlock ("open") the scrambled message ('ct'). It also checks that the
    # tamper-evident label ("openai-req") matches what the sender used.
    plaintext_json = recip_ctx.open(ct, aad=b"openai-req")
    
    # Step D: Derive the exact same 32-byte reply password ("resp_key") using the same
    # label ("openai-resp-key"). Now both sides hold the exact same secret reply key!
    resp_key = recip_ctx.export(b"openai-resp-key", 32)
    
    # Return the readable decrypted message and the shared reply key.
    return plaintext_json, resp_key


# ==============================================================================
# FUNCTION 4: LOCKING THE SERVER'S REPLY
# ==============================================================================
def seal_response(resp_key: bytes, response_json: bytes) -> dict:
    """
    Run by the RECEIVER (the secure server/enclave) when replying.
    Uses the shared 'resp_key' to lock the answer before sending it back.
    """
    # Step A: Generate a 12-byte "Nonce" (Number Used Once).
    # Even if the server sends the exact same answer twice with the same key, adding
    # a random nonce ensures the scrambled output looks completely different each time,
    # preventing hackers from spotting patterns.
    nonce = os.urandom(12)
    
    # Step B: Use the ChaCha20Poly1305 cipher with our shared 'resp_key' and 'nonce'
    # to scramble the reply ('response_json'). We attach a new tamper-evident label
    # ("openai-resp") to prove this is a response, not a recycled request.
    ct = ChaCha20Poly1305(resp_key).encrypt(nonce, response_json, b"openai-resp")
    
    # Step C: Pack the random nonce (needed to unlock it) and the scrambled reply
    # into Base64 text format to send back over the internet.
    return {
        "nonce_b64": base64.b64encode(nonce).decode("ascii"),
        "ciphertext_b64": base64.b64encode(ct).decode("ascii"),
    }


# ==============================================================================
# FUNCTION 5: UNLOCKING THE SERVER'S REPLY ON THE CLIENT
# ==============================================================================
def open_response(resp_key: bytes, resp_envelope: dict) -> bytes:
    """
    Run by the original SENDER (the user/client) when the reply arrives.
    Uses the 'resp_key' saved earlier to unlock and read the server's answer.
    """
    # Step A: Convert the Base64 text back into raw bytes for the nonce and ciphertext.
    nonce = base64.b64decode(resp_envelope["nonce_b64"])
    ct = base64.b64decode(resp_envelope["ciphertext_b64"])
    
    # Step B: Use the shared 'resp_key' and the provided 'nonce' to unlock the
    # ciphertext ('ct'), verifying the "openai-resp" label hasn't been tampered with.
    # Returns the original, readable JSON response!
    return ChaCha20Poly1305(resp_key).decrypt(nonce, ct, b"openai-resp")