use worse_core::{self, log::info};

fn main() {
    let _log_guard = worse_core::log::init(worse_core::log::LogConfig::cli_preset()).unwrap();

    info!("hi");
}
