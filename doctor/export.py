"""
Dataset Doctor: Standalone Script & Experiment Export Engine (Phase 19).
Exports standalone Python reproduction scripts with hardcoded learned parameters
and zero reliance on the `doctor` package.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import pandas as pd

from doctor.manifest import ExperimentManifest


def export_standalone_script(
    pipeline: Any,
    manifest: Optional[ExperimentManifest] = None,
    raw_csv_path: str = "dataset.csv",
    train_csv_out: str = "train_clean.csv",
    test_csv_out: str = "test_clean.csv",
    target_column: Optional[str] = "target",
) -> str:
    """
    Generates a standalone script for replaying cleaning on an input CSV.
    """
    raw_csv_path_clean = str(raw_csv_path).replace("\\", "/")
    train_csv_out_clean = str(train_csv_out).replace("\\", "/")
    test_csv_out_clean = str(test_csv_out).replace("\\", "/")
    if pipeline is None:
        from doctor.pipeline import RemediationPipeline

        pipeline = RemediationPipeline()
    pipeline_code = pipeline.export_reproduce_code().split('\nif __name__ == "__main__":', 1)[0]

    manifest_metadata = ""
    if manifest:
        manifest_metadata = f"""
# =====================================================================
# EXPERIMENT MANIFEST & CRYPTOGRAPHIC PROVENANCE
# Manifest Version:    {manifest.manifest_version}
# Raw Dataset SHA-256: {manifest.raw_dataset_hash}
# Clean Train SHA-256: {manifest.clean_train_hash}
# Clean Test SHA-256:  {manifest.clean_test_hash}
# Target Column:       {manifest.split_provenance.target_column!r}
# Train Rows:          {manifest.split_provenance.train_rows}
# Test Rows:           {manifest.split_provenance.test_rows}
# =====================================================================
"""

    script = f'''"""
Standalone Dataset Doctor Reproduction Script.
Generated from the recorded cleaning configuration.
Zero external doctor package dependencies required.
"""
import sys
import hashlib
import numpy as np
import pandas as pd

{manifest_metadata}

{pipeline_code}


def compute_sha256(df: pd.DataFrame) -> str:
    """Computes exact SHA-256 hash of DataFrame."""
    return hashlib.sha256(df.to_csv(index=True).encode("utf-8")).hexdigest()


def main():
    print("Dataset Doctor: Executing Standalone Reproduction...")
    raw_path = {raw_csv_path_clean!r}
    
    try:
        raw_df = pd.read_csv(raw_path, keep_default_na=False)
    except Exception as e:
        print(f"Error loading {{raw_path}}: {{e}}")
        sys.exit(1)

    print(f"Loaded raw dataset: {{len(raw_df)}} rows x {{len(raw_df.columns)}} columns")

    # Apply deterministic cleaning
    clean_df = clean_dataset(raw_df, is_test=False)
    print(f"Transformed dataset: {{len(clean_df)}} rows x {{len(clean_df.columns)}} columns")

    # Save clean dataset
    clean_df.to_csv({train_csv_out_clean!r}, index=False)
    print("Clean dataset saved successfully to", {train_csv_out_clean!r})
    print(f"Clean DataFrame SHA-256: {{compute_sha256(clean_df)}}")


if __name__ == "__main__":
    main()
'''
    return script

