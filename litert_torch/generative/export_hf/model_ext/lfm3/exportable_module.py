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
"""Split-cache (NPU) prefill and decode exportables for LFM3.

The core split-cache exportables emit `kv_slice_k` / `kv_slice_v` lists, which
number the slices by position in the list. LFM3 mixes conv and attention
layers, so the slices are named by layer index to match the `kv_cache_*_{i}`
inputs, and each conv layer emits its whole next state as `kv_slice_c_{i}`
(LiteRT-LM copies it over `kv_cache_c_{i}`).
"""

from litert_torch.generative.export_hf.core import cache as cache_lib
from litert_torch.generative.export_hf.core.split_cache import exportable_module as split_cache_module


class _Lfm3SplitCacheMixin:
  """Names the cache slices by layer index and adds the conv states."""

  def post_process_kv_cache(self, output_cache):
    slices = {}
    for i, layer in enumerate(output_cache.layers):
      if isinstance(layer, cache_lib.LiteRTLMConvCacheLayer):
        slices[f'kv_slice_c_{i}'] = layer.conv_states
      else:
        slices[f'kv_slice_k_{i}'] = layer.keys[1]
        slices[f'kv_slice_v_{i}'] = layer.values[1]
    return slices


class Lfm3SplitCachePrefill(
    _Lfm3SplitCacheMixin,
    split_cache_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLMPrefill,
):
  """Split-cache prefill."""


class Lfm3SplitCacheDecode(
    _Lfm3SplitCacheMixin,
    split_cache_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLMGenerate,
):
  """Split-cache decode."""
