"""`stripped_binary`: an executable without the symbol table that the Rattle linker writes."""

def _stripped_binary_impl(ctx):
    binary = ctx.attr.binary[DefaultInfo].files_to_run.executable
    out = ctx.actions.declare_file(ctx.label.name)
    ctx.actions.run(
        executable = ctx.executable._strip,
        arguments = [binary.path, out.path],
        inputs = [binary],
        outputs = [out],
        mnemonic = "Strip",
        progress_message = "Stripping %{label}",
    )
    return [DefaultInfo(executable = out, files = depset([out]))]

stripped_binary = rule(
    implementation = _stripped_binary_impl,
    doc = "A copy of `binary` with only the bytes that its loadable segments map.",
    executable = True,
    attrs = {
        "binary": attr.label(doc = "The executable to strip.", mandatory = True, executable = True, cfg = "target"),
        "_strip": attr.label(default = "//tools/strip", executable = True, cfg = "exec"),
    },
)
