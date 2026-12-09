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
"""Built-in `ModelExtension` for Liquid Foundation Model 3 (`lfm3`).

LFM3 ships its modeling code as remote code (export with
`trust_remote_code=True`). `patch.py` adapts the model instance;
`exportable_module.py` holds the split-cache (NPU) prefill and decode.
"""

from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.lfm3 import exportable_module
from litert_torch.generative.export_hf.model_ext.lfm3 import patch


def _build_executor_metadata(
    source_model_artifacts,
    export_config,
    exported_model_artifacts,
    executor_metadata=None,
):
  """The default state buffers, plus LFM3's sliding window.

  LiteRT-LM's handwritten NPU masks (`use_hw_masking_for_npu`, which
  `get_export_defaults` turns on) use a 512-token window unless the metadata
  names one, and the default builder names it only for ring-buffer caches.
  """
  # Deferred import: `metadata_builder` imports the extension registry.
  from litert_torch.generative.export_hf.model_ext import metadata_builder  # pylint: disable=g-import-not-at-top

  executor_metadata = metadata_builder.build_executor_metadata(
      source_model_artifacts,
      export_config,
      exported_model_artifacts,
      executor_metadata,
  )
  settings = executor_metadata.llm_executor_metadata.attention_mask_settings
  if not settings.sliding_window_size:
    settings.sliding_window_size = (
        source_model_artifacts.model_config.sliding_window
    )
  return executor_metadata


@extension_lib.register_model_extension(override=False)
class Lfm3Extension(extension_lib.ModelExtension):
  """Built-in extension for LFM3 hybrid short-conv + attention LLMs."""

  model_types = ('lfm3',)
  extra_kwargs_keys = patch.EXTRA_KWARGS_KEYS

  def get_export_defaults(self, config_dict, task=None, target='cpu_gpu'):
    """See base class."""
    del config_dict, task
    # The target presets turn the Jinja template off; LFM3's thinking channel
    # is rendered by it.
    export_kwargs = {'use_jinja_template': True}
    if str(target or '').startswith('npu'):
      # LiteRT-LM's NPU executor uses its handwritten components only when the
      # bundle asks for them; the auxiliary model's cache update it runs
      # otherwise takes seconds per decode step.
      export_kwargs.update(
          enable_neon_for_npu_greedy_sampling=True,
          use_hw_masking_for_npu=True,
          use_hw_cache_update_for_npu=True,
      )
    return extension_lib.ExportDefaults(export_kwargs=export_kwargs)

  def patch_model(self, model, export_config):
    return patch.patch_lfm3_model(model, export_config)

  def get_prefill_decode_exportables(self, model_config, export_config):
    del model_config
    if export_config.split_cache:
      return (
          exportable_module.Lfm3SplitCachePrefill,
          exportable_module.Lfm3SplitCacheDecode,
      )
    return None

  def get_executor_metadata_builder(self, model_config):
    del model_config
    return _build_executor_metadata
