# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from data_designer.plugins import Plugin, PluginType

detection_transform_plugin = Plugin(
    config_qualified_name="anonymizer.engine.workflow_columns.detection.config.DetectionTransformConfig",
    impl_qualified_name="anonymizer.engine.workflow_columns.detection.impl.DetectionTransformGenerator",
    plugin_type=PluginType.COLUMN_GENERATOR,
)

decision_validation_plugin = Plugin(
    config_qualified_name="anonymizer.engine.workflow_columns.detection.config.DecisionValidationConfig",
    impl_qualified_name="anonymizer.engine.workflow_columns.detection.impl.DecisionValidationGenerator",
    plugin_type=PluginType.COLUMN_GENERATOR,
)

augmentation_plugin = Plugin(
    config_qualified_name="anonymizer.engine.workflow_columns.detection.config.AugmentationConfig",
    impl_qualified_name="anonymizer.engine.workflow_columns.detection.impl.AugmentationGenerator",
    plugin_type=PluginType.COLUMN_GENERATOR,
)

regex_detection_plugin = Plugin(
    config_qualified_name="anonymizer.engine.workflow_columns.detection.config.RegexDetectionConfig",
    impl_qualified_name="anonymizer.engine.workflow_columns.detection.impl.RegexDetectionGenerator",
    plugin_type=PluginType.COLUMN_GENERATOR,
)
