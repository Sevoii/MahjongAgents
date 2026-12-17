# Epsilon Prism (placeholder)

Not imported yet: the port is still being fixed in its own repository (`EpsilonPrismPort`).

What will land here: the Rust state/encoder (`epsilon_rs`) and the PyTorch network and agent (`epsilon_torch`) of
Epsilon-Prism v760 from [KoutaChan/Epsilon](https://github.com/KoutaChan/Epsilon), as a VecEnv agent and a seat bot.

**License when imported: GPL-3.0-or-later** (it is a port of Epsilon's GPL-3.0 code); the upstream weights are MIT
and stay out of git (`weights/`). Nothing outside this directory may import it: runners load it by name through the
`mjagents.agents` entry point group.
