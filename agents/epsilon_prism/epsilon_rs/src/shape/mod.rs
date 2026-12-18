// SPDX-License-Identifier: GPL-3.0-or-later
//! `calculate/shape` (see each submodule for the Java file it ports and what riichienv-core covers).
pub mod analyzer;
pub mod decomposition;
pub mod state;
pub mod table;
pub mod view;

pub use analyzer::{HandShapeAnalysisBuffer, HandShapeAnalyzer, ImprovingTilesBuffer};
pub use decomposition::WinningDecompositionCursor;
pub use state::{HandShapeCursor, HandShapeState, TileCountBuffer};
pub use view::HandShapeView;
