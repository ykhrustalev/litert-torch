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
"""Tests for the LFM3 `ModelExtension`."""

import json
import types

from litert_torch.generative.export_hf import export
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.model_ext import metadata_builder
from litert_torch.generative.export_hf.model_ext.lfm3 import extension as lfm3_extension
import transformers

from absl.testing import absltest as googletest

# The handwritten NPU components the extension turns on for NPU targets.
_NPU_SETTINGS = (
    "enable_neon_for_npu_greedy_sampling",
    "use_hw_masking_for_npu",
    "use_hw_cache_update_for_npu",
)


class Lfm3ExtensionTest(googletest.TestCase):

  def _checkpoint(self):
    ckpt_dir = self.create_tempdir()
    ckpt_dir.create_file(
        "config.json", content=json.dumps({"model_type": "lfm3"})
    )
    return ckpt_dir.full_path

  def test_split_cache_export_turns_on_handwritten_npu_components(self):
    plan = export.export(self._checkpoint(), split_cache=True, dry_run=True)

    self.assertEqual(plan.target, "npu")
    for name in _NPU_SETTINGS:
      self.assertIs(plan.export_kwargs[name], True)
      self.assertEqual(plan.sources[name], export.SOURCE_MODEL)
    self.assertNotIn("use_hw_ple_for_npu", plan.export_kwargs)
    self.assertTrue(plan.export_kwargs["use_jinja_template"])

  def test_user_npu_setting_wins(self):
    plan = export.export(
        self._checkpoint(),
        split_cache=True,
        use_hw_masking_for_npu=False,
        dry_run=True,
    )

    self.assertIs(plan.export_kwargs["use_hw_masking_for_npu"], False)
    self.assertEqual(plan.sources["use_hw_masking_for_npu"], export.SOURCE_USER)
    self.assertIs(plan.export_kwargs["use_hw_cache_update_for_npu"], True)

  def test_cpu_gpu_export_has_no_npu_settings(self):
    plan = export.export(self._checkpoint(), dry_run=True)

    self.assertEqual(plan.target, "cpu_gpu")
    for name in _NPU_SETTINGS:
      self.assertNotIn(name, plan.export_kwargs)
    self.assertTrue(plan.export_kwargs["use_jinja_template"])

  def test_extra_kwargs_knobs_accepted_by_export(self):
    knobs = {
        "lfm3_query_block_size": 0,
        "lfm3_sliding_query_block_size": 64,
        "lfm3_lm_head_scale": 1.0,
        "lfm3_ffn_scale": 1.0,
        "lfm3_plain_rms_norm": False,
        "lfm3_native_rotate_half": True,
        "lfm3_native_spread_gate": True,
    }
    plan = export.export(
        self._checkpoint(),
        split_cache=True,
        dry_run=True,
        **knobs,
    )
    for key, val in knobs.items():
      self.assertEqual(plan.export_kwargs[key], val)
      self.assertEqual(plan.sources[key], export.SOURCE_USER)
    cfg = exportable_module.ExportableModuleConfig(
        model=self._checkpoint(),
        split_cache=True,
        extra_kwargs=knobs,
    )
    self.assertEqual(cfg.extra_kwargs, knobs)

  def _npu_executor_metadata(self, **export_kwargs):
    ext = lfm3_extension.Lfm3Extension()
    config = transformers.PretrainedConfig()
    config.model_type = "lfm3"
    config.num_hidden_layers = 3
    config.layer_types = ["conv", "full_attention", "sliding_attention"]
    config.sliding_window = 256
    source_model_artifacts = export_lib.SourceModelArtifacts(
        model=types.SimpleNamespace(config=config),
        model_config=config,
        text_model_config=config,
        tokenizer=types.SimpleNamespace(),
    )
    export_config = exportable_module.ExportableModuleConfig(
        model="dummy",
        split_cache=True,
        **ext.get_export_defaults({}, target="npu").export_kwargs,
        **export_kwargs,
    )
    return ext.get_executor_metadata_builder(config)(
        source_model_artifacts,
        export_config,
        export_lib.ExportedModelArtifacts(),
    )

  # TODO(b/542876170): Remove the skip once litert-torch requires a
  # litert-lm-builder release that includes `LlmNpuExecutorMetadata`.
  @googletest.skipUnless(
      metadata_builder.HAS_NPU_EXECUTOR_METADATA,
      "Installed litert_lm executor_metadata proto predates"
      " LlmNpuExecutorMetadata.",
  )
  def test_npu_export_defaults_reach_executor_metadata(self):
    executor_metadata = self._npu_executor_metadata()

    npu_metadata = executor_metadata.llm_npu_executor_metadata
    for name in _NPU_SETTINGS:
      self.assertTrue(npu_metadata.HasField(name))
      self.assertTrue(getattr(npu_metadata, name))
    self.assertFalse(npu_metadata.HasField("use_hw_ple_for_npu"))
    llm_metadata = executor_metadata.llm_executor_metadata
    self.assertEqual(
        llm_metadata.attention_mask_settings.sliding_window_size, 256
    )

  @googletest.skipUnless(
      metadata_builder.HAS_NPU_EXECUTOR_METADATA,
      "Installed litert_lm executor_metadata proto predates"
      " LlmNpuExecutorMetadata.",
  )
  def test_ring_buffer_export_has_window_length_caches(self):
    executor_metadata = self._npu_executor_metadata(
        cache_length=2048, sliding_window_ring_buffer_size=256
    )

    llm_metadata = executor_metadata.llm_executor_metadata
    buffers = {b.prefill_input_name: b for b in llm_metadata.state_buffers}
    state_buffer = metadata_builder.executor_metadata_pb2.StateBuffer
    for name, kind in (
        ("kv_cache_k_2", state_buffer.TYPE_LOCAL_KEY_CACHE),
        ("kv_cache_v_2", state_buffer.TYPE_LOCAL_VALUE_CACHE),
    ):
      self.assertEqual(buffers[name].type, kind)
      self.assertEqual(buffers[name].minimum_sequence_length, 256)
      self.assertEqual(buffers[name].maximum_sequence_length, 256)
    self.assertEqual(
        buffers["kv_cache_k_1"].type, state_buffer.TYPE_GLOBAL_KEY_CACHE
    )
    self.assertEqual(buffers["kv_cache_k_1"].maximum_sequence_length, 2048)
    self.assertEqual(
        llm_metadata.attention_mask_settings.sliding_window_size, 256
    )
    npu_metadata = executor_metadata.llm_npu_executor_metadata
    for name in _NPU_SETTINGS:
      self.assertTrue(getattr(npu_metadata, name))


if __name__ == "__main__":
  googletest.main()
