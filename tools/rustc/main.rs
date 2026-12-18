// rustc's view of Bob: the modules of src/, listed as src/main.rt lists them. See README.md.

#[path = "../../src/cli.rt"]
mod cli;
#[path = "../../src/csg.rt"]
mod csg;
#[path = "../../src/export.rt"]
mod export;
#[path = "../../src/lang.rt"]
mod lang;
#[path = "../../src/math.rt"]
mod math;
#[path = "../../src/mesh.rt"]
mod mesh;
#[path = "../../src/ops.rt"]
mod ops;
#[path = "../../src/render.rt"]
mod render;

fn main() {
    cli::run();
}
