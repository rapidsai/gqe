// Generates the `gqe.proto` messages that gqe-cli sends, with `prost::Name` impls so the Any type
// URLs are derived instead of hardcoded.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=../../proto/physical_plan.proto");
    println!("cargo:rerun-if-changed=../../proto/expression.proto");
    println!("cargo:rerun-if-changed=../../proto/data_type.proto");
    println!("cargo:rerun-if-changed=../../proto/copy_extension.proto");

    let mut cfg = prost_build::Config::new();
    cfg.enable_type_names();
    cfg.compile_protos(
        &[
            "../../proto/physical_plan.proto",
            "../../proto/copy_extension.proto",
        ],
        &["../../proto/"],
    )?;
    Ok(())
}
