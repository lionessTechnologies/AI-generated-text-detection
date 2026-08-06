import torch, struct, math, bisect, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download
from tqdm import tqdm

number_of_parameters = "0.5B"
local_model_path = "./models/Qwen2.5-" + number_of_parameters
model_name = "Qwen/Qwen2.5-" + number_of_parameters
os.makedirs(local_model_path, exist_ok=True)

if not os.path.exists(os.path.join(local_model_path, "model.safetensors")):
    print("Downloading model...")
    snapshot_download(
        repo_id=model_name,
        local_dir=local_model_path,
        local_dir_use_symlinks=False,
    )
    print("Model downloaded!")
else:
    print("Model exists.")

print("Loading model and tokenizer...")

device = "cuda" if torch.cuda.is_available() else "cpu"
if not torch.cuda.is_available():
    print("gpu not available")
    exit()

print(f"PyTorch hardware detected: {device.upper()}")

tokenizer = AutoTokenizer.from_pretrained(local_model_path, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    local_model_path,
    dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
model.eval()

print(f"Model actually loaded on {model.device}")

# ================= TARGET WORDS CONFIGURATION (EXPANDED) ===================







# ================= ARITHMETIC CODING ===================

def get_cum_freqs(logits_tensor):
    with torch.no_grad():
        probs = torch.softmax(logits_tensor.float(), dim=-1)
        scale = 1 << 24
        counts = (probs * scale).to(torch.int64)
        counts = torch.clamp(counts, min=1)
        cum_freqs = torch.zeros(len(counts) + 1, dtype=torch.int64, device=logits_tensor.device)
        torch.cumsum(counts, dim=0, out=cum_freqs[1:])
        total_freq = cum_freqs[-1].item()
    return cum_freqs.cpu().numpy(), total_freq


class ArithmeticEncoder:
    def __init__(self):
        self.low = 0
        self.high = 0xFFFFFFFF
        self.pending_bits = 0
        self.out_bits = []

    def encode(self, cum_freqs, symbol_idx, total_freq):
        range_ = self.high - self.low + 1
        low_count = cum_freqs[symbol_idx]
        high_count = cum_freqs[symbol_idx + 1]

        self.high = self.low + (range_ * high_count) // total_freq - 1
        self.low = self.low + (range_ * low_count) // total_freq

        while True:
            if self.high < 0x80000000:
                self.write_bit(0)
            elif self.low >= 0x80000000:
                self.write_bit(1)
                self.low -= 0x80000000
                self.high -= 0x80000000
            elif self.low >= 0x40000000 and self.high < 0xC0000000:
                self.pending_bits += 1
                self.low -= 0x40000000
                self.high -= 0x40000000
            else:
                break
            self.low = (self.low << 1) & 0xFFFFFFFF
            self.high = ((self.high << 1) | 1) & 0xFFFFFFFF

    def write_bit(self, bit):
        self.out_bits.append(bit)
        for _ in range(self.pending_bits):
            self.out_bits.append(bit ^ 1)
        self.pending_bits = 0

    def finish(self):
        self.pending_bits += 1
        if self.low < 0x40000000:
            self.write_bit(0)
        else:
            self.write_bit(1)
        return self.out_bits


class ArithmeticDecoder:
    def __init__(self, bit_list):
        self.bit_list = bit_list
        self.bit_idx = 0
        self.low = 0
        self.high = 0xFFFFFFFF
        self.value = 0
        for _ in range(32):
            self.value = (self.value << 1) | self.read_bit()

    def read_bit(self):
        if self.bit_idx < len(self.bit_list):
            b = self.bit_list[self.bit_idx]
            self.bit_idx += 1
            return b
        return 0

    def decode(self, cum_freqs, total_freq):
        range_ = self.high - self.low + 1
        offset = self.value - self.low
        target = ((offset + 1) * total_freq - 1) // range_

        symbol_idx = bisect.bisect_right(cum_freqs, target) - 1

        low_count = cum_freqs[symbol_idx]
        high_count = cum_freqs[symbol_idx + 1]

        self.high = self.low + (range_ * high_count) // total_freq - 1
        self.low = self.low + (range_ * low_count) // total_freq

        while True:
            if self.high < 0x80000000:
                pass
            elif self.low >= 0x80000000:
                self.low -= 0x80000000
                self.high -= 0x80000000
                self.value -= 0x80000000
            elif self.low >= 0x40000000 and self.high < 0xC0000000:
                self.low -= 0x40000000
                self.high -= 0x40000000
                self.value -= 0x40000000
            else:
                break
            self.low = (self.low << 1) & 0xFFFFFFFF
            self.high = ((self.high << 1) | 1) & 0xFFFFFFFF
            self.value = (self.value << 1) | self.read_bit()

        return symbol_idx


# ================= BIT/BYTE UTILS ===================

def bits_to_bytes(bits):
    byte_arr = bytearray()
    for i in range(0, len(bits), 8):
        chunk = bits[i:i + 8]
        byte_val = 0
        for bit in chunk:
            byte_val = (byte_val << 1) | bit
        byte_val <<= (8 - len(chunk))
        byte_arr.append(byte_val)
    return bytes(byte_arr)


def bytes_to_bits(data, num_bits):
    bits = []
    for b in data:
        for i in range(7, -1, -1):
            bits.append((b >> i) & 1)
    return bits[:num_bits]


# ================= COMPRESSION ===================

def llm_compress(text: str) -> tuple[bytes, dict]:
    """Returns a tuple of: (the compressed data in bytes, statistics dictionary)"""
    if isinstance(text, bytes):
        text = text.decode('utf-8')

    if not text: return b'', {}
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not tokens: return b'', {}

    # If only 1 token, just store it
    if len(tokens) == 1:
        data = struct.pack('>III', tokens[0], 1, 0)
        return data, {}

    encoder = ArithmeticEncoder()
    past_key_values = None

    # Initialize statistics variables based on the internal dictionary
    stats = {
        "target_raw_bytes": 0,
        "target_compressed_bits": 0,
        "other_raw_bytes": len(tokenizer.decode([tokens[0]]).encode('utf-8')),  # The first token
        "other_compressed_bits": 32  # Bit size of the first token's encoding in the header
    }

    pbar = tqdm(total=len(tokens) - 1, desc="Compressing", unit="token")
    for i in range(1, len(tokens)):
        input_ids = torch.tensor([[tokens[i - 1]]], dtype=torch.long, device=model.device)

        with torch.no_grad():
            outputs = model(input_ids, past_key_values=past_key_values, use_cache=True)
            logits = outputs.logits[0, -1]
            past_key_values = outputs.past_key_values

        cum_freqs, total_freq = get_cum_freqs(logits)
        encoder.encode(cum_freqs, tokens[i], total_freq)

        # Calculate ongoing statistics
        low_count = cum_freqs[tokens[i]]
        high_count = cum_freqs[tokens[i] + 1]
        prob = (high_count - low_count) / total_freq

        # Theoretical bit cost of this token in arithmetic coding
        bit_cost = -math.log2(prob) if prob > 0 else 0

        # Original size of the token in bytes
        token_byte_len = len(tokenizer.decode([tokens[i]]).encode('utf-8'))

        stats["other_raw_bytes"] += token_byte_len
        stats["other_compressed_bits"] += bit_cost

        pbar.update(1)

    pbar.close()
    bits = encoder.finish()
    ac_bytes = bits_to_bytes(bits)

    header = struct.pack('>III', tokens[0], len(tokens), len(bits))

    return header + ac_bytes, stats


def llm_decompress(compressed: bytes) -> str:
    if not compressed: return ''
    if len(compressed) < 12:
        raise ValueError("Data too short")

    first_token, num_tokens, num_bits = struct.unpack('>III', compressed[:12])
    tokens = [first_token]

    if num_tokens == 1:
        return tokenizer.decode(tokens, skip_special_tokens=True)

    bits = bytes_to_bits(compressed[12:], num_bits)
    decoder = ArithmeticDecoder(bits)

    past_key_values = None

    pbar = tqdm(total=num_tokens - 1, desc="Decompressing", unit="token")
    for i in range(1, num_tokens):
        input_ids = torch.tensor([[tokens[-1]]], dtype=torch.long, device=model.device)

        with torch.no_grad():
            outputs = model(input_ids, past_key_values=past_key_values, use_cache=True)
            logits = outputs.logits[0, -1]
            past_key_values = outputs.past_key_values

        cum_freqs, total_freq = get_cum_freqs(logits)
        next_token = decoder.decode(cum_freqs, total_freq)
        tokens.append(next_token)
        pbar.update(1)

    pbar.close()

    return tokenizer.decode(tokens, skip_special_tokens=True)