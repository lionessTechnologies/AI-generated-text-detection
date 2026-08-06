import zlib, lzma, bz2, pickle, brotli
import pyppmd as ppmd
import zstandard as zstd
from dahuffman import HuffmanCodec
from LLM_compression import llm_compress




# 1. ZLIB - The standard (LZ77)
def compress_zlib(data: bytes) -> bytes:
    return zlib.compress(data, level=9)

# 2. LZMA - Heavy compression (Lempel-Ziv + Range Coding)
def compress_lzma(data: bytes) -> bytes:
    return lzma.compress(data, preset=lzma.PRESET_EXTREME)

# 3. Bzip2 - Excellent for text (BWT + Huffman)
def compress_bz2(data: bytes) -> bytes:
    return bz2.compress(data, compresslevel=9)

# 4. Huffman - Header improvement
def compress_huffman_optimized(data: bytes) -> bytes:
    if not data: return b""
    codec = HuffmanCodec.from_data(data)
    payload = codec.encode(data)
    # Instead of pickling the entire object, we only save the frequency table as a simple dict
    # This saves tens of bytes of overhead
    counts = codec.get_code_table()
    header = pickle.dumps(counts, protocol=pickle.HIGHEST_PROTOCOL)
    return header + payload

# 5. Brotli - Specifically designed for web text (Context Modeling)
def compress_brotli(data: bytes) -> bytes:
    if not data: return b""
    # Quality 11 is the highest and uses advanced statistical models
    return brotli.compress(data, quality=11, mode=brotli.MODE_TEXT)



def compress_ppmd_refined(data: bytes) -> bytes:
    if not data: return b""

    return ppmd.compress(data)


def compress_zstd(data: bytes, level: int = 22) -> bytes:
    if not data:
        return b""

    cctx = zstd.ZstdCompressor(level=level, threads=-1)
    return cctx.compress(data)


ALGORITHMS = {
    "Huffman": compress_huffman_optimized,
    "LZ77": compress_lzma,
    "ZLIB": compress_zlib,
    "Bzip2": compress_bz2,
    "Brotli": compress_brotli,
    "PPMd": compress_ppmd_refined,
    "Zstd": compress_zstd,
   "Qwen2.5-0.5B (LLM model)":llm_compress
}



def get_best_compression(text: str):
    if not text or not text.strip():
        return 0,0.0, "Empty",None

    original_bytes = text.encode('utf-8')
    orig_len = len(original_bytes)

    print(f"Original size: {orig_len} bytes")
    print("-" * 55)

    results = {}
    failed_algos = [] # List to store failed algorithms

    # Step 1: Collect data from all algorithms
    for name, func in ALGORITHMS.items():
        try:
            compressed_data = func(original_bytes)
            comp_len = len(compressed_data)
            results[name] = comp_len
        except Exception as e:
            print(e)
            failed_algos.append((name, str(e)))
            exit()
    # If all failed
    if not results:
        for name, error in failed_algos:
            print(f"{name:<25} | Failed: {error}")
        print("-" * 55)
        return len(text),100.0, "None",None

    # Step 2: Sort results
    # Sort the dictionary by value (compressed file size) in descending order - largest to smallest (least efficient to most efficient)
    sorted_results = sorted(results.items(), key=lambda item: item[1], reverse=True)

    # Step 3: Print sorted results
    for name, comp_len in sorted_results:
        ratio = (comp_len / orig_len) * 100
        print(f"{name:<25} | {comp_len:>7} bytes | {ratio:>6.2f}%")

    # Print failed algorithms (if any) at the end of the list
    for name, error in failed_algos:
        print(f"{name:<25} | Failed: {error}")

    print("-" * 55)

    # Step 4: Find the best algorithm
    # Since we sorted from largest to smallest, the last element [-1] is necessarily the most efficient algorithm
    best_algo = sorted_results[-1][0]
    min_size = sorted_results[-1][1]
    best_ratio = (min_size / orig_len) * 100

    return min_size, round(best_ratio, 2), best_algo,results