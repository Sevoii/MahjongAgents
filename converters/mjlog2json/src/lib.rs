pub mod api;
pub mod macros;
pub mod mjai_format;
pub mod tenhou_format;
pub mod xml_format;
pub mod xml_json_conv;

pub use mjai_format::Event;

#[pyo3::pymodule]
mod mjlog2json {
    use anyhow::Result;
    use pyo3::prelude::*;

    #[pyfunction]
    fn convert_xml_to_tenhou(content_xml: String) -> Result<String> {
        crate::api::convert_xml_to_tenhou(content_xml)
    }

    #[pyfunction]
    fn convert_tenhou_to_mjai(tenhou: String) -> Result<String> {
        crate::api::convert_tenhou_to_mjai(tenhou)
    }

    #[pyfunction]
    fn convert_xml_to_mjai(content_xml: String) -> Result<String> {
        crate::api::convert_xml_to_mjai(content_xml)
    }

    /// mjai (JSON array or one event per line) -> tenhou.net/6 JSON. `east_only` overrides the game length.
    #[pyfunction]
    #[pyo3(signature = (text, east_only=None))]
    fn convert_mjai_to_tenhou(text: String, east_only: Option<bool>) -> Result<String> {
        crate::api::convert_mjai_to_tenhou_with(text, east_only)
    }
}
