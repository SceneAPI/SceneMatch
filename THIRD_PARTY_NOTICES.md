# Third-Party Notices

This repository contains sfmapi backend plugins (the Vismatch matcher plugin and
the HLOC backend-action wrapper) under the Apache-2.0 license.

The upstream Hierarchical Localization project is included as a git submodule at
`third_party/hloc` and remains licensed under Apache-2.0. A copy of that license
is stored at `LICENSES/Hierarchical-Localization-Apache-2.0.txt`.

The wrapper invokes HLOC as an external Python package. It does not relicense or
vendored-copy HLOC source beyond the submodule reference.
