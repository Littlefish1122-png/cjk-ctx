"""7B 量化模型的 logprob 打分器（llama.cpp C API，ctypes，零第三方推理依赖）。

为什么不用 0.5B ONNX：小模型有明显位置偏置，且 ONNX 会话加载在 2GB 可用内存下反复失败。
为什么用 Q2_K GGUF + mmap：本机可用内存约 2.3 GB，7B FP16 装不下；Q2_K 约 2.9 GB，
llama.cpp 用内存映射按需换页，可以跑起来（慢，但能跑）。

打分方式与 v5 的 llm_gen.LocalQwen.score_text 完全一致：
带 ChatML 指令的完整文本，逐 token 平均 log P(token | 前文)。
这样 raw/restored/encoded 三条件只在"上下文表示形式"上不同，消除字母输出偏置。
"""
from __future__ import annotations

import ctypes
import os

os.environ.setdefault("GGML_LOG_LEVEL", "error")  # 避免 llama.cpp 把 2000+ 行图日志刷进 stdout
from ctypes import c_bool, c_float, c_int, c_int8, c_int32, c_size_t, c_uint32, c_void_p, POINTER, Structure
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "local_model" / "qwen2.5-7b-instruct-q2_k.gguf"
DEFAULT_DLL = ROOT / "llama" / "llama.dll"

SYSTEM_PROMPT = "你是一个中文古籍阅读理解助手。仔细阅读上文，回答填空问题，只输出填入的词语本身，不要解释。"


class _ModelParams(Structure):
    _fields_ = [
        ("devices", c_void_p), ("tensor_buft_overrides", c_void_p),
        ("n_gpu_layers", c_int32), ("split_mode", c_int), ("load_mode", c_int),
        ("lazy_mode", c_int), ("main_gpu", c_int32), ("tensor_split", c_void_p),
        ("progress_callback", c_void_p), ("progress_callback_user_data", c_void_p),
        ("kv_overrides", c_void_p),
        ("vocab_only", c_bool), ("check_tensors", c_bool), ("use_extra_bufts", c_bool),
        ("no_host", c_bool), ("no_alloc", c_bool), ("load_mtp", c_bool),
    ]


class _ContextParams(Structure):
    _fields_ = [
        ("n_ctx", c_uint32), ("n_batch", c_uint32), ("n_ubatch", c_uint32),
        ("n_seq_max", c_uint32), ("n_rs_seq", c_uint32),
        ("n_outputs_max", c_uint32), ("n_outputs_max_per_seq", c_uint32),
        ("n_threads", c_int32), ("n_threads_batch", c_int32),
        ("ctx_type", c_int), ("rope_scaling_type", c_int), ("pooling_type", c_int),
        ("attention_type", c_int), ("flash_attn_type", c_int),
        ("rope_freq_base", c_float), ("rope_freq_scale", c_float),
        ("yarn_ext_factor", c_float), ("yarn_attn_factor", c_float),
        ("yarn_beta_fast", c_float), ("yarn_beta_slow", c_float),
        ("yarn_orig_ctx", c_uint32),
        ("cb_eval", c_void_p), ("cb_eval_user_data", c_void_p),
        ("type_k", c_int), ("type_v", c_int),
        ("moe_cache_size", c_size_t), ("moe_cache_cpu_share", c_float),
        ("abort_callback", c_void_p), ("abort_callback_data", c_void_p),
        ("embeddings", c_bool), ("offload_kqv", c_bool), ("no_perf", c_bool),
        ("op_offload", c_bool), ("swa_full", c_bool), ("kv_unified", c_bool),
        ("samplers", c_void_p), ("n_samplers", c_size_t), ("ctx_other", c_void_p),
    ]


class _Batch(Structure):
    _fields_ = [
        ("n_tokens", c_int32),
        ("token", POINTER(c_int32)), ("embd", c_void_p),
        ("pos", POINTER(c_int32)), ("n_seq_id", POINTER(c_int32)),
        ("seq_id", POINTER(POINTER(c_int32))), ("logits", POINTER(c_int8)),
    ]


class Llama7B:
    """Qwen2.5-7B-Instruct Q2_K 的逐 token logprob 打分器。"""

    def __init__(self, model: str | Path | None = None, dll: str | Path | None = None,
                 n_ctx: int = 512, threads: int = 4):
        import numpy as np
        self.np = np
        self.model_path = Path(model) if model else DEFAULT_MODEL
        dll_path = Path(dll) if dll else DEFAULT_DLL
        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF 模型不存在: {self.model_path}")
        if not dll_path.exists():
            raise FileNotFoundError(f"llama.dll 不存在: {dll_path}")
        os.add_dll_directory(str(dll_path.parent))
        lib = ctypes.CDLL(str(dll_path))
        self.lib = lib
        # 新版 llama.cpp 把 CPU 后端拆到 ggml-cpu-*.dll，必须先注册后端，
        # 否则 llama_model_load_from_file 会报 "no backends are loaded"。
        ggml = ctypes.CDLL(str(dll_path.parent / "ggml.dll"))
        ggml.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
        ggml.ggml_backend_load_all_from_path.restype = None
        ggml.ggml_backend_load_all_from_path(str(dll_path.parent).encode("utf-8"))
        self.ggml = ggml

        lib.llama_model_default_params.restype = _ModelParams
        lib.llama_context_default_params.restype = _ContextParams
        lib.llama_model_load_from_file.argtypes = [ctypes.c_char_p, _ModelParams]
        lib.llama_model_load_from_file.restype = c_void_p
        lib.llama_model_get_vocab.argtypes = [c_void_p]
        lib.llama_model_get_vocab.restype = c_void_p
        lib.llama_vocab_n_tokens.argtypes = [c_void_p]
        lib.llama_vocab_n_tokens.restype = c_int32
        lib.llama_init_from_model.argtypes = [c_void_p, _ContextParams]
        lib.llama_init_from_model.restype = c_void_p
        lib.llama_tokenize.argtypes = [c_void_p, ctypes.c_char_p, c_int32,
                                       POINTER(c_int32), c_int32, c_bool, c_bool]
        lib.llama_tokenize.restype = c_int32
        lib.llama_memory_clear.argtypes = [c_void_p, c_bool]
        lib.llama_memory_seq_rm.argtypes = [c_void_p, c_int32, c_int32, c_int32]
        lib.llama_memory_seq_rm.restype = c_bool
        lib.llama_get_memory.argtypes = [c_void_p]
        lib.llama_get_memory.restype = c_void_p
        lib.llama_decode.argtypes = [c_void_p, _Batch]
        lib.llama_decode.restype = c_int32
        lib.llama_get_logits_ith.argtypes = [c_void_p, c_int32]
        lib.llama_get_logits_ith.restype = POINTER(c_float)
        lib.llama_free.argtypes = [c_void_p]
        lib.llama_model_free.argtypes = [c_void_p]

        mp = lib.llama_model_default_params()
        mp.n_gpu_layers = 0  # 纯 CPU，避免尝试不存在的 GPU
        self.model = lib.llama_model_load_from_file(str(self.model_path).encode("utf-8"), mp)
        if not self.model:
            raise RuntimeError("llama_model_load_from_file 失败（内存不足或 GGUF 损坏）")
        self.vocab = lib.llama_model_get_vocab(self.model)
        self.n_vocab = lib.llama_vocab_n_tokens(self.vocab)
        cp = lib.llama_context_default_params()
        cp.n_ctx, cp.n_batch, cp.n_ubatch = n_ctx, n_ctx, n_ctx
        cp.n_outputs_max = cp.n_batch  # 新版必须显式开输出，否则 get_logits_ith 为 NULL
        cp.n_outputs_max_per_seq = cp.n_batch
        cp.n_threads = cp.n_threads_batch = threads
        cp.embeddings = False
        self.ctx = lib.llama_init_from_model(self.model, cp)
        if not self.ctx:
            raise RuntimeError("llama_init_from_model 失败")
        self.n_ctx = n_ctx
        self.n_calls = 0

    def tokenize(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        buf = (c_int32 * (len(raw) + 16))()
        n = self.lib.llama_tokenize(self.vocab, raw, len(raw), buf, len(buf), False, True)
        if n < 0:
            buf = (c_int32 * (-n + 16))()
            n = self.lib.llama_tokenize(self.vocab, raw, len(raw), buf, len(buf), False, True)
        if n < 0:
            raise RuntimeError(f"tokenize 失败: {n}")
        return list(buf[:n])

    def _logits_rows(self, ids: list[int]):
        """一次前向，返回每个位置预测下一个 token 的 logits 视图。"""
        lib = self.lib
        lib.llama_memory_clear(lib.llama_get_memory(self.ctx), True)
        n = len(ids)
        toks = (c_int32 * n)(*ids)
        pos = (c_int32 * n)(*range(n))
        n_seq = (c_int32 * n)(*[1] * n)
        lg = (c_int8 * n)(*[1] * n)  # 所有位置都输出 logits
        batch = _Batch(n, ctypes.cast(toks, POINTER(c_int32)), None,
                       ctypes.cast(pos, POINTER(c_int32)),
                       ctypes.cast(n_seq, POINTER(c_int32)), None,
                       ctypes.cast(lg, POINTER(c_int8)))
        rc = lib.llama_decode(self.ctx, batch)
        if rc < 0:
            raise RuntimeError(f"llama_decode 失败: {rc}")
        self.n_calls += 1
        for i in range(n - 1):
            yield self.np.ctypeslib.as_array(lib.llama_get_logits_ith(self.ctx, i),
                                             shape=(self.n_vocab,))

    def score_text(self, text: str) -> float:
        """与 v5 完全相同的打分口径：ChatML 指令 + 文本，平均 token logprob。"""
        np = self.np
        prompt = (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                  f"<|im_start|>user\n{text}<|im_end|>\n"
                  f"<|im_start|>assistant\n")
        ids = self.tokenize(prompt)
        if len(ids) < 2:
            return -1e9
        total = 0.0
        for i, row in enumerate(self._logits_rows(ids)):
            target = ids[i + 1]
            m = float(row.max())
            # 分块 logsumexp，避免大数组一次性 exp
            z = 0.0
            for s in range(0, self.n_vocab, 16384):
                z += float(np.exp(row[s:s + 16384] - m).sum())
            total += float(row[target]) - (m + float(np.log(z)))
        return total / (len(ids) - 1)

    def _decode(self, ids: list[int], start_pos: int = 0, all_logits: bool = False):
        """前向一批 token；all_logits=False 时只输出最后一个位置的 logits。"""
        lib = self.lib
        n = len(ids)
        if n == 0:
            return
        toks = (c_int32 * n)(*ids)
        pos = (c_int32 * n)(*range(start_pos, start_pos + n))
        n_seq = (c_int32 * n)(*[1] * n)
        flags = [1] * n if all_logits else [0] * (n - 1) + [1]
        lg = (c_int8 * n)(*flags)
        batch = _Batch(n, ctypes.cast(toks, POINTER(c_int32)), None,
                       ctypes.cast(pos, POINTER(c_int32)),
                       ctypes.cast(n_seq, POINTER(c_int32)), None,
                       ctypes.cast(lg, POINTER(c_int8)))
        rc = lib.llama_decode(self.ctx, batch)
        if rc < 0:
            raise RuntimeError(f"llama_decode 失败: {rc}")
        self.n_calls += 1

    def _row(self, idx: int):
        return self.np.ctypeslib.as_array(
            self.lib.llama_get_logits_ith(self.ctx, idx), shape=(self.n_vocab,))

    def _logprob(self, row, target: int) -> float:
        np = self.np
        m = float(row.max())
        z = 0.0
        for s in range(0, self.n_vocab, 16384):
            z += float(np.exp(row[s:s + 16384] - m).sum())
        return float(row[target]) - (m + float(np.log(z)))

    def score_pair(self, context: str, candidate: str, window: int = 0, tail: int = 16) -> float:
        """P(candidate | context) 的平均 token logprob，前缀 KV cache 复用。

        window>0 时只取挖空位前后各 window 字（v7 提速）：7B Q2_K 纯 CPU 下
        前缀每多 20 字就多约 1 秒；三条件用同一 window，条件间比较仍公平。
        window=0 保持 v6 口径（用完整上下文），便于复现旧数字。
        """
        lib, np = self.lib, self.np
        if "＿＿" in context:
            before, after = context.split("＿＿", 1)
            if window:
                before = before[-window:]
                after = after[:window]
            prefix = f"古籍填空：{before}"
            tail_text = candidate + after[:tail]
        else:
            # 码字方案下挖空位可能被编码掉，退化为在末尾附加候选。
            if window:
                context = f"…{context[-window:]}"
            prefix = f"古籍填空：{context}答案："
            tail_text = candidate
        cached = getattr(self, "_prefix", None)
        if cached is None or cached[0] != prefix:
            lib.llama_memory_clear(lib.llama_get_memory(self.ctx), True)
            pre_ids = self.tokenize(prefix)
            self._decode(pre_ids, 0, False)
            p = len(pre_ids)
            # get_logits_ith 的下标是 batch token 下标；只标记了最后一个输出，故取 p-1
            first_row = np.array(self._row(p - 1), copy=True)
            self._prefix = (prefix, pre_ids, first_row)
        else:
            _, pre_ids, first_row = cached
            p = len(pre_ids)
            lib.llama_memory_seq_rm(lib.llama_get_memory(self.ctx), 0, p, -1)

        tail = self.tokenize(tail_text)
        if not tail:
            return -1e9
        total = self._logprob(first_row, tail[0])
        if len(tail) > 1:
            self._decode(tail[:-1], p, True)
            for j in range(len(tail) - 1):
                total += self._logprob(self._row(j), tail[j + 1])
        # 与 v5 一致：整句（候选+后文）长度归一化
        return total / len(tail)

    def close(self):
        if getattr(self, "ctx", None):
            self.lib.llama_free(self.ctx)
            self.ctx = None
        if getattr(self, "model", None):
            self.lib.llama_model_free(self.model)
            self.model = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
