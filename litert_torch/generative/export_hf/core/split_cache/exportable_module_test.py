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
"""Tests for split cache exportable modules."""

from litert_torch.generative.export_hf.core import cache as cache_lib
from litert_torch.generative.export_hf.core.split_cache import exportable_module
import torch

from absl.testing import absltest as googletest


def _conv_cache(conv_states):
  return cache_lib.LiteRTLMCache(
      [cache_lib.LiteRTLMConvCacheLayer(conv_states, layer_type="conv")]
  )


class CacheUpdateTest(googletest.TestCase):

  def test_conv_state_from_slice_only_with_real_tokens(self):
    old, new = torch.randn(1, 8, 2), torch.randn(1, 8, 2)
    for valid, want in (
        ([[True, True, False]], new),
        ([[False, False, False]], old),
    ):
      with self.subTest(valid=valid):
        out = exportable_module.CacheUpdate()(
            _conv_cache(new),
            _conv_cache(old.clone()),
            torch.tensor([4, 5, 0], dtype=torch.int32),
            torch.tensor(valid),
        )
        got = out["kv_cache"].layers[0].conv_states
        self.assertTrue(torch.equal(got, want))


if __name__ == "__main__":
  googletest.main()
