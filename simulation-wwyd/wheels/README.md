# wheels/

`setup.sh` installs the simulator from wheels in this folder (`pip install --no-index --find-links wheels`).
They are built from this branch by `simulation-wwyd-build/build_wheels.sh` (manylinux_2_28 x86_64, CPython 3.10–3.13) and
committed, so that a clone can run `setup.sh`. Rebuild them whenever the engine or Epsilon Prism changes:

| File | sha256 |
|---|---|
| `epsilon_rs-0.1.0-cp310-cp310-manylinux_2_28_x86_64.whl` | `80c6c71091022ec9d7c7154e2b34d0f78a35e39a6d6023a866bbb461e324b6e6` |
| `epsilon_rs-0.1.0-cp311-cp311-manylinux_2_28_x86_64.whl` | `86f9f98d5312a64b6d6b3fb109822156a2cf578d9d24ec1bbd7c22a7c8e420b5` |
| `epsilon_rs-0.1.0-cp312-cp312-manylinux_2_28_x86_64.whl` | `3d977befc0e600f4329cd97361ced341eb55e32d09724ee0f63cbe837237595a` |
| `epsilon_rs-0.1.0-cp313-cp313-manylinux_2_28_x86_64.whl` | `3467eb6ea7ff13131fb258147325eee60778766b9bbb6a96913d39ccdec88ee2` |
| `mjagents-0.1.0-py3-none-any.whl` | `08c4374d72b9b73950c0416b38964fb856953a2b7e6fa00600145b32b441746a` |
| `mjagents_epsilon_prism-0.1.0-py3-none-any.whl` | `c164a8d290a20663fbe114925f5ab9d617f9f14a907b32dff136e7442c4b2475` |
| `mjsim-0.0.0-py3-none-any.whl` | `597f28723d9503b2632e14fdd6a0a5af69dcc57b1cb6f3e05f1536a45e54ec7c` |
| `riichienv-0.4.12-cp310-cp310-manylinux_2_28_x86_64.whl` | `af92addc4b954e298055b73dfd6ba2efd7609d07e5e0bbec471ce5d1a8f4ff51` |
| `riichienv-0.4.12-cp311-cp311-manylinux_2_28_x86_64.whl` | `f42f3888f2d851345ec5db7953a6a2ed07d309bb33fa6d94d41247927038ad59` |
| `riichienv-0.4.12-cp312-cp312-manylinux_2_28_x86_64.whl` | `b5d7b841d5ef9837b8311dc5b03420a97291d4fd6c6640adbeeadf98ee42698f` |
| `riichienv-0.4.12-cp313-cp313-manylinux_2_28_x86_64.whl` | `1c30f5b1ad6db19c44c6ef574a3322f0f1d6dbe24c1527133dbbce6827e4b602` |
| `riichienv_ext-0.1.0-cp310-cp310-manylinux_2_28_x86_64.whl` | `d07d3738bd49ad727b51b675dc1b613eedfc9084bede3eae73e284cb5fce2f5a` |
| `riichienv_ext-0.1.0-cp311-cp311-manylinux_2_28_x86_64.whl` | `bca8965396e0088cdbb126a3c3fe66e6bc9efaca6378a22575af2c2890bb642d` |
| `riichienv_ext-0.1.0-cp312-cp312-manylinux_2_28_x86_64.whl` | `a0fdf4aae2d375e783bb91f836c3a87cf01ba46b3ba3a5fa7fe701dfd44e9b5f` |
| `riichienv_ext-0.1.0-cp313-cp313-manylinux_2_28_x86_64.whl` | `b035200cd14e23158cacccbfae7ac7d733cb3092a19be21ee9196afc33ef44e4` |
