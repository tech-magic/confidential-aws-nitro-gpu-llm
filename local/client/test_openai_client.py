from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-attested-hpke")

res = client.chat.completions.create(
    model="Meta-Llama-3.1-8B-Instruct-Confidential",
    messages=[
        {"role": "system", "content": "You are a helpful AI security and confidential computing assistant."},
        {"role": "user", "content": "Explain why Nitro Enclaves protect model embeddings."},
    ],
    max_tokens=150,
)

print(res.choices[0].message.content)