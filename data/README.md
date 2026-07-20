# Bundled beta dataset

This directory contains the representative HOA015 and HOA046
hip-osteoarthritis datasets and the HEA123 and HEA164 healthy-control datasets
used by the public teaching beta. Students can select the HOA and HEA datasets
independently.
The application reads the C3D files directly from
`data/Patient+Healthy Files` on Linux, macOS, and Windows.

`Patient_Metadata.xlsx` is retained as source metadata. The application’s
runtime participant index is defined in `local_client.py` so the teaching flow
does not depend on spreadsheet parsing during startup.

The files were supplied from a publicly available research gait dataset for
research and pedagogical use. The precise originating repository citation and
redistribution statement should be added here before expanding the beta into a
broader public dataset catalogue.

For local development with data stored elsewhere, set the environment variable
`HIPOA_LOCAL_DATA_DIR` to a directory with the same HOA/HEA folder structure.
