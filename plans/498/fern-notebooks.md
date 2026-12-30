<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Render Anonymizer notebooks as Fern MDX

Use the same standalone Python exporter as Safe Synthesizer. Configure
Anonymizer's saved outputs, legacy setup link, and notebook paths in its
mise task. Use the existing notebook runner and publish workflow during the
migration.

Static MDX keeps the existing Fern navigation and gives readers the notebook
content as part of the tutorial page. Data Designer's React viewer remains
an option after cutover.

Validate the generated tutorials in both documentation builds. Exercise saved
tables and images with a synthetic fixture and verify that the Fern export
can be checked without writing files or executing the notebook. Merge
independently of the Safe Synthesizer changes.
