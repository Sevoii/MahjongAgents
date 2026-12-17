# Provenance of riichienv_ext

`riichienv_ext` implements the **Mortal-46 action space** (the numbering of discards, calls, riichi, win, pass and
the kan-select stage used by Mortal) on top of RiichiEnv. It is a compatible interface, not a port: no Mortal or
libriichi source code was copied or consulted while writing it.

How it was written (RoboIchi, December 2026; plan: RoboIchi `docs/plans/riichienv_ext_plan.md`):

* **Clean room.** The coding agents were forbidden to open `libriichi/`, `mortal/` or any Mortal / libriichi source
  online. They worked from behavioural specifications written in the plan (section 3): the meaning of each of the 46
  indices, the red-five and kan-select rules, the tie-breaks when several engine actions share an index, and the
  event-row layout.
* **Review.** Every work package was reviewed for spec conformance and for the clean-room rule. The Mortal adapter
  (which does use libriichi as a library) was reviewed by a separate reviewer, so the clean-room reviewer never read
  libriichi. That adapter is not part of this crate or of this repository.
* **Test oracles.** Some tests compare against data produced by libriichi-based preprocessing (RoboIchi training
  shards). Those are program *outputs* used as expected values; none of that data is redistributed here.
* **License.** Originally released as Apache-2.0 inside RoboIchi by its sole author; relicensed to MIT by the same
  author for MahjongAgents. It links `riichienv-core` (Apache-2.0, `../riichienv`), whose license is unchanged.
