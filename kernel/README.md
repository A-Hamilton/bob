# kernel

The part of Bob written in plain Rattle (`.rt`), with contracts that the compiler proves when it builds
the crate. Everything else in Bob is in `../src`, as `.rs` files that Rattle compiles as its Rust dialect.
Every overflow, out-of-range index and division by zero there is checked and stops the program.

| Function | Contract |
|---|---|
| `is_closed(tris, n)` | A yes means `specs.Closed n tris`. Every corner names one of the first `n` vertices, no directed edge appears twice, and every edge is matched by its reverse. This is the check behind "watertight: ok". |
| `edges(tris)` | The three directed edges of each triangle, in order. |
| `in_range(tris, n)` | Yes exactly when every corner is below `n`. |
| `glb(json, bin)` | The bytes of a GLB file, laid out as glTF 2.0's "Binary glTF Layout" says, or `None` past the format's 4 GB limit. |

The definitions behind these contracts are in `specs/Lib.antt`. The proofs go in `proofs/`.

## Status

The contracts and specs are written. The proofs are not finished yet. Until `bazel build //kernel`
exits with 0, the kernel is built with `proved = False` and nothing here is guaranteed.
