# Copyright 2026 The LiteRT Torch Authors.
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
"""Tests for LFM3 model export patches."""

import types
from unittest import mock

from litert_torch.generative.export_hf.core import weights_loader
from litert_torch.generative.export_hf.core.split_cache import attention as split_cache_attention
from litert_torch.generative.export_hf.core.split_cache import attention_mask
from litert_torch.generative.export_hf.core.split_cache import cache as split_cache
from litert_torch.generative.export_hf.experimental.composites import short_conv as short_conv_composite
from litert_torch.generative.export_hf.model_ext.lfm3 import patch
import torch
from transformers import modeling_utils

from absl.testing import absltest as googletest


def _rotate_half(x):
  """The HF `rotate_half` the patch replaces."""
  x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
  return torch.cat((-x2, x1), dim=-1)


# The remote modeling module's names that the patched attention reads from the
# module of its class and that `patch_lfm3_model` matches by class name, here
# this one; `rotate_half` is looked up in the module of `Lfm3Model`.
ALL_ATTENTION_FUNCTIONS = modeling_utils.ALL_ATTENTION_FUNCTIONS
eager_attention_forward = None
rotate_half = _rotate_half


def apply_rotary_pos_emb(q, k, cos, sin):
  cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
  return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class _Attention(torch.nn.Module):
  """What the patched forward reads of `Lfm3Attention`: 4 heads, 2 KV heads."""

  def __init__(self, hidden=64, heads=4, kv_heads=2, head_dim=16):
    super().__init__()
    linear = lambda n, m: torch.nn.Linear(n, m, bias=False)
    self.q_proj = linear(hidden, heads * head_dim)
    self.k_proj = linear(hidden, kv_heads * head_dim)
    self.v_proj = linear(hidden, kv_heads * head_dim)
    self.o_proj = linear(heads * head_dim, hidden)
    self.gate_proj = linear(hidden, heads)
    self.q_norm = torch.nn.RMSNorm(head_dim, eps=1e-5)
    self.k_norm = torch.nn.RMSNorm(head_dim, eps=1e-5)
    self.layer_idx, self.head_dim, self.sliding_window = 0, head_dim, None
    self.num_key_value_groups, self.scaling = heads // kv_heads, head_dim**-0.5
    self.config = types.SimpleNamespace(
        _attn_implementation="lrt_split_cache_attention"
    )


class _ShortConv(torch.nn.Module):
  """What `Lfm3LiteRTShortConv` takes from `Lfm3ShortConv`: kernel size 7."""

  def __init__(self, hidden, bias):
    super().__init__()
    self.layer_idx = 0
    self.in_proj = torch.nn.Linear(hidden, 3 * hidden, bias=bias)
    self.conv = torch.nn.Conv1d(hidden, hidden, 7, groups=hidden, bias=bias)
    self.out_proj = torch.nn.Linear(hidden, hidden, bias=bias)


class Lfm3RMSNorm(torch.nn.Module):

  def __init__(self, size):
    super().__init__()
    self.weight = torch.nn.Parameter(torch.rand(size) + 0.5)
    self.variance_epsilon = 1e-5


class Lfm3MLP(torch.nn.Module):

  def __init__(self, size, inter=24):
    super().__init__()
    self.w1 = torch.nn.Linear(size, inter, bias=False)
    self.w3 = torch.nn.Linear(size, inter, bias=False)
    self.w2 = torch.nn.Linear(inter, size, bias=False)

  def forward(self, x):
    return self.w2(torch.nn.functional.silu(self.w1(x)) * self.w3(x))


class Lfm3DecoderLayer(torch.nn.Module):

  def __init__(self, size):
    super().__init__()
    self.ffn_norm = Lfm3RMSNorm(size)
    self.feed_forward = Lfm3MLP(size)


class Lfm3Model(torch.nn.Module):

  def __init__(self, vocab, size):
    super().__init__()
    self.embed_tokens = torch.nn.Embedding(vocab, size)
    self.layers = torch.nn.ModuleList([Lfm3DecoderLayer(size)])
    self.embedding_norm = Lfm3RMSNorm(size)


class Lfm3ForCausalLM(torch.nn.Module):

  def __init__(self, vocab=32, size=16):
    super().__init__()
    self.model = Lfm3Model(vocab, size)
    self.lm_head = torch.nn.Linear(size, vocab, bias=False)
    self.lm_head.weight = self.model.embed_tokens.weight  # tied, as in LFM3


class PatchTest(googletest.TestCase):

  def test_short_conv_matches_composite(self):
    torch.manual_seed(0)
    hidden = 16
    # (tokens, real tokens): decode, a full prefill, prefills with padding.
    cases = ((1, None), (8, None), (8, 8), (8, 5), (8, 1))
    for bias in (False, True):
      original = _ShortConv(hidden, bias)
      conv = patch.Lfm3LiteRTShortConv(original)
      for t, real in cases:
        with self.subTest(bias=bias, t=t, real=real):
          x = torch.randn(1, t, hidden)
          state = torch.randn(1, 6, hidden)
          cache = types.SimpleNamespace(
              layers=[types.SimpleNamespace(conv_states=state)]
          )
          mask, num_valid = None, None
          if real is not None:
            mask = torch.arange(t)[None] < real
            num_valid = torch.tensor([real], dtype=torch.int32)
          with mock.patch.object(
              short_conv_composite,
              "short_conv",
              wraps=short_conv_composite.short_conv,
          ) as composite:
            got = conv(x, past_key_values=cache, attention_mask=mask)
          # Decode computes the conv itself; a prefill calls the composite.
          self.assertEqual(composite.call_count, int(t > 1))
          want, want_state = short_conv_composite.short_conv(
              in_proj_out=original.in_proj(x),
              conv_state=state,
              conv_weight=original.conv.weight,
              conv_bias=original.conv.bias,
              num_valid_tokens=num_valid,
          )
          torch.testing.assert_close(
              got, original.out_proj(want), rtol=1e-5, atol=1e-5
          )
          torch.testing.assert_close(
              cache.layers[0].conv_states, want_state, rtol=0, atol=0
          )

  def test_split_cache_moves_final_norm_scale_into_lm_head(self):
    model = Lfm3ForCausalLM()
    table = model.model.embed_tokens.weight.detach().clone()
    norm_weight = model.model.embedding_norm.weight.detach().clone()
    x = torch.randn(2, 3, 16) * 50
    want = model.lm_head(patch.PlainRMSNorm(norm_weight, 1e-5)(x))
    split, plain = (types.SimpleNamespace(split_cache=s) for s in (True, False))
    with patch.patch_lfm3_model(model, split):
      head, norm = model.lm_head, model.model.embedding_norm
      self.assertTrue(torch.equal(head.weight, table * 8))
      self.assertTrue(torch.equal(norm.weight, norm_weight / 8))
      self.assertTrue(torch.equal(model.model.embed_tokens.weight, table))
      self.assertTrue(torch.equal(head(norm(x)), want))  # exact: powers of 2
    self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
    with patch.patch_lfm3_model(model, plain):
      self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)

  def test_split_cache_moves_ffn_norm_scale_into_w1_w3(self):
    model = Lfm3ForCausalLM()
    layer = model.model.layers[0]
    mlp = layer.feed_forward
    w1, w3 = (w.weight.detach().clone() for w in (mlp.w1, mlp.w3))
    norm_weight = layer.ffn_norm.weight.detach().clone()
    x = torch.randn(2, 3, 16) * 50
    want = mlp(patch.PlainRMSNorm(norm_weight, 1e-5)(x))
    with patch.patch_lfm3_model(model, types.SimpleNamespace(split_cache=True)):
      self.assertTrue(torch.equal(mlp.w1.weight, w1 * 4))
      self.assertTrue(torch.equal(mlp.w3.weight, w3 * 4))
      self.assertTrue(torch.equal(layer.ffn_norm.weight, norm_weight / 4))
      self.assertTrue(torch.equal(mlp(layer.ffn_norm(x)), want))  # exact: powers of 2
    self.assertTrue(torch.equal(mlp.w1.weight, w1))
    self.assertIsInstance(layer.ffn_norm, Lfm3RMSNorm)

  def test_split_cache_refuses_meta_weights(self):
    # How export_lib loads a checkpoint for use_v2.
    with weights_loader.init_params_on_meta():
      model = Lfm3ForCausalLM()
    norm, head = model.model.embedding_norm, model.lm_head
    split, plain = (types.SimpleNamespace(split_cache=s) for s in (True, False))
    with self.assertRaisesRegex(ValueError, "use_v2"):
      with patch.patch_lfm3_model(model, split):
        pass
    self.assertIs(model.model.embedding_norm, norm)
    self.assertIs(model.lm_head, head)
    with patch.patch_lfm3_model(model, plain):
      self.assertIs(model.lm_head, head)

  def test_rotate_half_by_matmul(self):
    x = torch.randn(1, 4, 3, 128)
    torch.testing.assert_close(
        patch.rotate_half_by_matmul(x), _rotate_half(x), rtol=0, atol=0
    )

  def test_plain_rms_norm_matches_rms_norm(self):
    weight = torch.nn.Parameter(torch.rand(64) + 0.5)
    norm = patch.PlainRMSNorm(weight, 1e-5)
    for scale in (1e-4, 1e-2, 1.0, 100.0):
      x = torch.randn(2, 3, 64) * scale
      want = weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
      torch.testing.assert_close(norm(x), want, rtol=1e-5, atol=1e-6)

  def test_real_slots_from_split_mask(self):
    builder = attention_mask.SplitAttentionMask(context_size=16)
    valid = torch.tensor([[True] * 5 + [False] * 3])
    mask = builder(torch.zeros((1, 8), dtype=torch.int32), torch.tensor(4), valid)
    self.assertTrue(torch.equal(patch._real_slots_from_split_mask(mask), valid))

  def test_real_slots_from_split_mask_with_litert_lm_masks(self):
    # LiteRT-LM's C++ masks hold -1e9 (float32) or -inf (float16), and their
    # padding rows see the real slots: only the diagonal marks a padding slot.
    valid = torch.tensor([[True] * 5 + [False] * 3])
    causal = torch.ones(8, 8, dtype=torch.bool).tril()
    for masked in (-1e9, float("-inf")):
      with self.subTest(masked=masked):
        block = torch.where(causal & valid, 0.0, masked)
        mask = torch.cat([torch.zeros(8, 4), block], -1)[None, None]
        self.assertTrue(
            torch.equal(patch._real_slots_from_split_mask(mask), valid)
        )

  def test_query_blocks_equal_one_block(self):
    torch.manual_seed(0)
    attention, s, head_dim = _Attention(), 40, 16
    caches = (torch.randn(1, 2, s, head_dim), torch.randn(1, 2, head_dim, s))
    # A full layer, a sliding layer with a cache longer than its window, and
    # one whose cache is its window, which takes all queries in one block.
    for window in (None, s // 2, s):
      for t in (32, 64, 128):
        with self.subTest(window=window, t=t):
          hidden = torch.randn(1, t, 64)
          angles = torch.arange(t)[None, :, None] * torch.rand(1, 1, head_dim)
          # 10 cached tokens visible, the last 5 of this call's slots padding.
          mask = attention_mask.SplitAttentionMask(context_size=s)(
              torch.zeros((1, t), dtype=torch.int32),
              torch.tensor(10),
              torch.arange(t)[None] < t - 5,
          )
          run = lambda: patch._attention_forward(
              attention,
              hidden,
              (angles.cos(), angles.sin()),
              mask,
              split_cache.LiteRTLMSplitCacheLayer(*caches),
              k_ts_idx=2,
              v_ts_idx=3,
          )[0]
          queries = []
          hook = attention.q_proj.register_forward_hook(
              lambda m, x, y: queries.append(x[0].shape[1])
          )
          attention.sliding_window = window
          with mock.patch.object(
              patch,
              "_query_block_attention_forward",
              wraps=patch._query_block_attention_forward,
          ) as blocked:
            blocks = run()
          with mock.patch.object(patch, "_QUERY_BLOCK", t):
            whole = run()  # The exporter's split-cache attention.
          hook.remove()
          size = t if window == s else 26
          self.assertEqual(blocked.call_count, 1)
          self.assertEqual(
              queries, [min(size, t - i) for i in range(0, t, size)] + [t]
          )
          # Bit for bit on Linux x86_64; up to 1.3e-7 apart on macOS arm64.
          torch.testing.assert_close(blocks, whole, rtol=0, atol=1e-6)

  def test_sliding_layer_floors_decode_mask(self):
    torch.manual_seed(0)
    attention, s, head_dim = _Attention(), 40, 16
    caches = (torch.randn(1, 2, s, head_dim), torch.randn(1, 2, head_dim, s))
    hidden, angles = torch.randn(1, 1, 64), torch.rand(1, 1, head_dim)
    # LiteRT-LM's decode mask: 10 cached tokens and the new one visible.
    mask = torch.full((1, 1, 1, s + 1), -1e9)
    mask[..., :10] = 0.0
    mask[..., -1] = 0.0
    seen = []

    def interface(module, query, key, value, attention_mask, **kwargs):
      seen.append(attention_mask)
      return split_cache_attention.split_cache_attention(
          module, query, key, value, attention_mask, **kwargs
      )

    outputs = []
    with mock.patch.dict(
        globals(),
        ALL_ATTENTION_FUNCTIONS=types.SimpleNamespace(
            get_interface=lambda *_: interface
        ),
    ):
      for window in (None, s):
        attention.sliding_window = window
        outputs.append(
            patch._attention_forward(
                attention,
                hidden,
                (angles.cos(), angles.sin()),
                mask,
                split_cache.LiteRTLMSplitCacheLayer(*caches),
                k_ts_idx=2,
                v_ts_idx=3,
            )[0]
        )
    # -3e4 is finite in the TPU's 16-bit floats; the float32 result is the same.
    self.assertTrue(torch.equal(seen[0], mask))
    self.assertTrue(torch.equal(seen[1], mask.clamp(min=-3e4)))
    torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)

  def test_reentry_is_noop(self):
    model = Lfm3ForCausalLM()
    table = model.model.embed_tokens.weight.detach().clone()
    w1 = model.model.layers[0].feed_forward.w1.weight.detach().clone()
    cfg = types.SimpleNamespace(split_cache=True)
    with patch.patch_lfm3_model(model, cfg):
      with patch.patch_lfm3_model(model, cfg):
        self.assertTrue(torch.equal(model.lm_head.weight, table * 8))
        self.assertTrue(
            torch.equal(model.model.layers[0].feed_forward.w1.weight, w1 * 4)
        )
      # Still patched inside the outer context.
      self.assertTrue(torch.equal(model.lm_head.weight, table * 8))
    self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
    self.assertTrue(
        torch.equal(model.model.layers[0].feed_forward.w1.weight, w1)
    )

  def test_only_decoder_norms_are_replaced(self):
    class MultimodalWrapper(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.lm = Lfm3ForCausalLM()
        self.encoder_norm = Lfm3RMSNorm(16)

    wrapper = MultimodalWrapper()
    orig_encoder_norm = wrapper.encoder_norm
    with patch.patch_lfm3_model(wrapper, types.SimpleNamespace(split_cache=True)):
      self.assertIsInstance(wrapper.lm.model.embedding_norm, patch.PlainRMSNorm)
      self.assertIsInstance(
          wrapper.lm.model.layers[0].ffn_norm, patch.PlainRMSNorm
      )
      self.assertIs(wrapper.encoder_norm, orig_encoder_norm)
    self.assertIsInstance(wrapper.lm.model.embedding_norm, Lfm3RMSNorm)

  def test_restores_modules_on_setup_error(self):
    class Lfm3ShortConv(_ShortConv):
      pass

    container = torch.nn.Module()
    orig_conv = Lfm3ShortConv(16, bias=False)
    orig_head = torch.nn.Linear(16, 32, bias=False)
    container.conv = orig_conv
    container.lm_head = orig_head
    with self.assertRaisesRegex(ValueError, "no Lfm3Model"):
      with patch.patch_lfm3_model(
          container, types.SimpleNamespace(split_cache=True)
      ):
        pass
    self.assertIs(container.conv, orig_conv)
    self.assertIs(container.lm_head, orig_head)

  def test_scales_one_disable_rescales_and_allow_meta(self):
    model = Lfm3ForCausalLM()
    w1 = model.model.layers[0].feed_forward.w1.weight.detach().clone()
    norm_w = model.model.embedding_norm.weight.detach().clone()
    ffn_norm_w = model.model.layers[0].ffn_norm.weight.detach().clone()
    cfg = types.SimpleNamespace(
        split_cache=True,
        extra_kwargs={"lfm3_lm_head_scale": 1.0, "lfm3_ffn_scale": 1.0},
    )
    with patch.patch_lfm3_model(model, cfg):
      self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
      self.assertTrue(
          torch.equal(model.model.layers[0].feed_forward.w1.weight, w1)
      )
      self.assertIsInstance(model.model.embedding_norm, patch.PlainRMSNorm)
      self.assertTrue(torch.equal(model.model.embedding_norm.weight, norm_w))
      self.assertTrue(
          torch.equal(model.model.layers[0].ffn_norm.weight, ffn_norm_w)
      )

    # Meta weights are allowed when both rescales are 1.0, rejected otherwise.
    with weights_loader.init_params_on_meta():
      meta_model = Lfm3ForCausalLM()
    with patch.patch_lfm3_model(meta_model, cfg):
      self.assertIs(
          meta_model.lm_head.weight, meta_model.model.embed_tokens.weight
      )
      self.assertIsInstance(meta_model.model.embedding_norm, patch.PlainRMSNorm)
      self.assertTrue(meta_model.model.embedding_norm.weight.is_meta)
    partial_cfg = types.SimpleNamespace(
        split_cache=True,
        extra_kwargs={"lfm3_lm_head_scale": 1.0, "lfm3_ffn_scale": 4.0},
    )
    with self.assertRaisesRegex(ValueError, "use_v2"):
      with patch.patch_lfm3_model(meta_model, partial_cfg):
        pass

  def test_plain_rms_norm_false_keeps_original_norm_class(self):
    model = Lfm3ForCausalLM()
    orig_emb_norm = model.model.embedding_norm
    orig_ffn_norm = model.model.layers[0].ffn_norm
    orig_emb_w = orig_emb_norm.weight.detach().clone()
    orig_ffn_w = orig_ffn_norm.weight.detach().clone()

    # Without rescales: exact original norm modules and weights.
    cfg_no_scale = types.SimpleNamespace(
        split_cache=True,
        extra_kwargs={
            "lfm3_plain_rms_norm": "false",
            "lfm3_lm_head_scale": "1.0",
            "lfm3_ffn_scale": "1.0",
        },
    )
    with patch.patch_lfm3_model(model, cfg_no_scale):
      self.assertIs(model.model.embedding_norm, orig_emb_norm)
      self.assertIs(model.model.layers[0].ffn_norm, orig_ffn_norm)
      self.assertTrue(torch.equal(model.model.embedding_norm.weight, orig_emb_w))
      self.assertTrue(
          torch.equal(model.model.layers[0].ffn_norm.weight, orig_ffn_w)
      )

    # With default rescales: original norm class kept, weights rescaled & restored.
    cfg_scaled = types.SimpleNamespace(
        split_cache=True,
        extra_kwargs={"lfm3_plain_rms_norm": False},
    )
    with patch.patch_lfm3_model(model, cfg_scaled):
      self.assertIs(model.model.embedding_norm, orig_emb_norm)
      self.assertIs(model.model.layers[0].ffn_norm, orig_ffn_norm)
      self.assertTrue(
          torch.equal(model.model.embedding_norm.weight, orig_emb_w / 8)
      )
      self.assertTrue(
          torch.equal(model.model.layers[0].ffn_norm.weight, orig_ffn_w / 4)
      )
    self.assertTrue(torch.equal(model.model.embedding_norm.weight, orig_emb_w))
    self.assertTrue(
        torch.equal(model.model.layers[0].ffn_norm.weight, orig_ffn_w)
    )

  def test_query_block_knobs_and_unblocked_parity(self):
    torch.manual_seed(0)
    attention, s, head_dim = _Attention(), 40, 16
    caches = (torch.randn(1, 2, s, head_dim), torch.randn(1, 2, head_dim, s))
    t = 128
    hidden = torch.randn(1, t, 64)
    angles = torch.arange(t)[None, :, None] * torch.rand(1, 1, head_dim)
    mask = attention_mask.SplitAttentionMask(context_size=s)(
        torch.zeros((1, t), dtype=torch.int32),
        torch.tensor(10),
        torch.arange(t)[None] < t - 5,
    )

    def run(window, q_block, sliding_q_block):
      attention.sliding_window = window
      queries = []
      hook = attention.q_proj.register_forward_hook(
          lambda m, x, y: queries.append(x[0].shape[1])
      )
      try:
        with mock.patch.object(
            patch,
            "_query_block_attention_forward",
            wraps=patch._query_block_attention_forward,
        ) as blocked:
          out = patch._attention_forward(
              attention,
              hidden,
              (angles.cos(), angles.sin()),
              mask,
              split_cache.LiteRTLMSplitCacheLayer(*caches),
              query_block_size=q_block,
              sliding_query_block_size=sliding_q_block,
              k_ts_idx=2,
              v_ts_idx=3,
          )[0]
      finally:
        hook.remove()
      return out, queries, blocked.call_count

    # Full layer: q_block=0 disables blocking and matches q_block=26.
    out_unblocked, q_unblocked, calls_unblocked = run(None, 0, 0)
    out_blocked, q_blocked, calls_blocked = run(None, 26, 0)
    self.assertEqual(calls_unblocked, 0)
    self.assertEqual(q_unblocked, [t])
    self.assertEqual(calls_blocked, 1)
    self.assertEqual(q_blocked, [26, 26, 26, 26, 24])
    torch.testing.assert_close(out_unblocked, out_blocked, rtol=0, atol=1e-6)

    # Sliding window ring cache (window == s): sliding_q_block=32 tiles in 32s.
    out_sl_unblocked, q_sl_unblocked, calls_sl_unblocked = run(s, 0, 0)
    out_sl_tiled, q_sl_tiled, calls_sl_tiled = run(s, 26, 32)
    self.assertEqual(calls_sl_unblocked, 0)
    self.assertEqual(q_sl_unblocked, [t])
    self.assertEqual(calls_sl_tiled, 1)
    self.assertEqual(q_sl_tiled, [32, 32, 32, 32])
    torch.testing.assert_close(out_sl_tiled, out_sl_unblocked, rtol=0, atol=1e-6)

    # Sliding-only tiling when full blocking is disabled (q_block=0, sl=32).
    out_sl_only, q_sl_only, calls_sl_only = run(s, 0, 32)
    self.assertEqual(calls_sl_only, 1)
    self.assertEqual(q_sl_only, [32, 32, 32, 32])
    torch.testing.assert_close(out_sl_only, out_sl_unblocked, rtol=0, atol=1e-6)

    # Sliding layer with cache larger than window (e.g. ring 512 / full 2048
    # with window 256): positive sliding_q_block still applies.
    out_sl_big_0, q_sl_big_0, calls_sl_big_0 = run(s // 2, 0, 32)
    out_sl_big_26, q_sl_big_26, calls_sl_big_26 = run(s // 2, 26, 32)
    self.assertEqual(calls_sl_big_0, 1)
    self.assertEqual(q_sl_big_0, [32, 32, 32, 32])
    self.assertEqual(calls_sl_big_26, 1)
    self.assertEqual(q_sl_big_26, [32, 32, 32, 32])
    torch.testing.assert_close(out_sl_big_0, out_sl_unblocked, rtol=0, atol=1e-6)
    torch.testing.assert_close(
        out_sl_big_26, out_sl_unblocked, rtol=0, atol=1e-6
    )

  def test_patch_wires_query_block_knobs_to_attention(self):
    class Lfm3Attention(_Attention):
      pass

    model = Lfm3ForCausalLM()
    attn = Lfm3Attention()
    model.model.layers[0].self_attn = attn
    s, t, head_dim = 40, 64, 16
    caches = (torch.randn(1, 2, s, head_dim), torch.randn(1, 2, head_dim, s))
    hidden = torch.randn(1, t, 64)
    angles = torch.arange(t)[None, :, None] * torch.rand(1, 1, head_dim)
    mask = attention_mask.SplitAttentionMask(context_size=s)(
        torch.zeros((1, t), dtype=torch.int32),
        torch.tensor(10),
        torch.ones((1, t), dtype=torch.bool),
    )
    cfg = types.SimpleNamespace(
        split_cache=True,
        extra_kwargs={"lfm3_query_block_size": 0},
    )
    queries = []
    hook = attn.q_proj.register_forward_hook(
        lambda m, x, y: queries.append(x[0].shape[1])
    )
    try:
      with patch.patch_lfm3_model(model, cfg):
        attn(
            hidden,
            (angles.cos(), angles.sin()),
            mask,
            split_cache.LiteRTLMSplitCacheLayer(*caches),
            k_ts_idx=2,
            v_ts_idx=3,
        )
    finally:
      hook.remove()
    self.assertEqual(queries, [t])

  def test_native_rotate_half_flag_skips_matmul_patch(self):
    model = Lfm3ForCausalLM()
    # Default replaces `rotate_half` with `rotate_half_by_matmul` and restores it.
    with patch.patch_lfm3_model(model, types.SimpleNamespace(split_cache=True)):
      self.assertIs(rotate_half, patch.rotate_half_by_matmul)
    self.assertIs(rotate_half, _rotate_half)

    # With lfm3_native_rotate_half=True, `rotate_half` stays untouched.
    cfg_native = types.SimpleNamespace(
        split_cache=True,
        extra_kwargs={"lfm3_native_rotate_half": True},
    )
    with patch.patch_lfm3_model(model, cfg_native):
      self.assertIs(rotate_half, _rotate_half)
    self.assertIs(rotate_half, _rotate_half)

  def test_native_spread_gate_matches_matmul_and_wires_through_patch(self):
    torch.manual_seed(0)

    class Lfm3Attention(_Attention):
      pass

    attn = Lfm3Attention()
    hidden = torch.randn(1, 5, 64)
    gate_matmul = patch._spread_gate(attn, hidden, native=False)
    gate_native = patch._spread_gate(attn, hidden, native=True)
    torch.testing.assert_close(gate_native, gate_matmul, rtol=0, atol=0)

    # Verify full attention parity for both decode (t=1) and blocked prefill.
    s, head_dim = 40, 16
    caches = (torch.randn(1, 2, s, head_dim), torch.randn(1, 2, head_dim, s))
    for t, q_block in ((1, 26), (32, 0), (32, 16)):
      with self.subTest(t=t, q_block=q_block):
        h = torch.randn(1, t, 64)
        angles = torch.arange(t)[None, :, None] * torch.rand(1, 1, head_dim)
        mask = attention_mask.SplitAttentionMask(context_size=s)(
            torch.zeros((1, t), dtype=torch.int32),
            torch.tensor(10),
            torch.ones((1, t), dtype=torch.bool),
        )
        out_matmul = patch._attention_forward(
            attn,
            h,
            (angles.cos(), angles.sin()),
            mask,
            split_cache.LiteRTLMSplitCacheLayer(*caches),
            query_block_size=q_block,
            native_spread_gate=False,
            k_ts_idx=2,
            v_ts_idx=3,
        )[0]
        out_native = patch._attention_forward(
            attn,
            h,
            (angles.cos(), angles.sin()),
            mask,
            split_cache.LiteRTLMSplitCacheLayer(*caches),
            query_block_size=q_block,
            native_spread_gate=True,
            k_ts_idx=2,
            v_ts_idx=3,
        )[0]
        torch.testing.assert_close(out_native, out_matmul, rtol=0, atol=0)

    # Verify patch_lfm3_model passes lfm3_native_spread_gate=True into _spread_gate.
    model = Lfm3ForCausalLM()
    model.model.layers[0].self_attn = attn
    cfg = types.SimpleNamespace(
        split_cache=True,
        extra_kwargs={
            "lfm3_native_spread_gate": "true",
            "lfm3_query_block_size": 0,
        },
    )
    seen_native = []
    orig_spread = patch._spread_gate

    def spy_spread(mod, x, native=False):
      seen_native.append(native)
      return orig_spread(mod, x, native=native)

    h = torch.randn(1, 1, 64)
    angles = torch.rand(1, 1, head_dim)
    mask = torch.zeros((1, 1, 1, s + 1))
    with mock.patch.object(patch, "_spread_gate", side_effect=spy_spread):
      with patch.patch_lfm3_model(model, cfg):
        attn(
            h,
            (angles.cos(), angles.sin()),
            mask,
            split_cache.LiteRTLMSplitCacheLayer(*caches),
            k_ts_idx=2,
            v_ts_idx=3,
        )
    self.assertEqual(seen_native, [True])

  def test_invalid_extra_kwargs_rejected(self):
    model = Lfm3ForCausalLM()
    bad_cases = (
        {"lfm3_query_block_size": -1},
        {"lfm3_query_block_size": True},
        {"lfm3_query_block_size": 1.5},
        {"lfm3_sliding_query_block_size": -4},
        {"lfm3_sliding_query_block_size": 2.5},
        {"lfm3_lm_head_scale": 0.0},
        {"lfm3_lm_head_scale": -2.0},
        {"lfm3_ffn_scale": float("inf")},
        {"lfm3_ffn_scale": False},
        {"lfm3_plain_rms_norm": "maybe"},
        {"lfm3_native_rotate_half": "maybe"},
        {"lfm3_native_spread_gate": 123},
    )
    for extra in bad_cases:
      with self.subTest(extra=extra):
        cfg = types.SimpleNamespace(split_cache=True, extra_kwargs=extra)
        with self.assertRaises(ValueError):
          with patch.patch_lfm3_model(model, cfg):
            pass


if __name__ == "__main__":
  googletest.main()
